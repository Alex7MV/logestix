#!/usr/bin/env python3
"""Generate every derived representation of the logestix model registry.

`models/<org>/<model>.json` is the single source of truth for one ingested model.
Everything that used to be hand-maintained in five places is emitted from it:

    --header   -> model_manifest.h        (C++ table for guards and gate drivers)
    --cmake    -> model_targets.cmake     (ctest registration)
    --registry -> model_registry.inc      (LsxModelFactory registration)
    --docs     -> docs/MODELS.md          (the model catalogue)
    --check    -> regenerate the committed docs and fail on any difference

Emitted C++/CMake goes to the build tree and is never committed; only the
markdown is, and `--check` makes hand-editing it impossible.

Proof modes:
    --self-test <dir>   every schema violation is reported (used by ctest)
    --print-selfcheck-targets  one Paris SelfCheck target per line (serial sweep)
    --diff-cmake <base.json>  compare the emitted target set with a captured
                              ctest oracle, so a 35-row transcription cannot
                              drift silently

See docs/superpowers/specs/2026-11-06-model-manifest-design.md.
"""

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

STAGES = ("convert", "load", "model", "kernels", "selfcheck",
          "fsi", "code", "det", "mcp", "tool", "dec", "perf")

# stage -> (label, timeout seconds or 0 for none, sets SKIP_RETURN_CODE 4)
#
# These are the MAJORITY values measured across the 510 pre-migration targets
# (tests/fixtures/ctest/2026-11-06-baseline.json), not ideals: most model tests
# carry no timeout and no gpu lock, and gate targets carry no timeout at all.
# A target that differs states it in the manifest's `target_overrides`, and
# --diff-cmake proves the transcription is exact.
STAGE_DEFAULTS = {
    "convert": ("convert", 120, False),
    "load": ("inference", 0, True),
    "model": ("inference", 0, False),
    "kernels": ("inference", 0, True),
    "selfcheck": ("inference", 0, True),
    "fsi": ("inference", 0, True),
    "code": ("inference", 0, True),
    "det": ("inference", 0, True),
    "mcp": ("inference", 0, True),
    "tool": ("inference", 0, True),
    "dec": ("inference", 0, True),
    "perf": ("perf", 3000, True),
}

# stage -> default resource lock ("" = none)
# EVERY model stage allocates on the GPU: convert quantizes there, load uploads,
# and model/kernels/selfcheck/fsi/code/det/perf all decode. The table used to be
# empty except where the hand-written CMake happened to set a lock, and the
# result was 263 of 279 GPU-labelled targets unprotected — including 36 of 44
# `perf` targets, against AGENTS.md's claim that "every perf target" takes it.
# A per-stage opinion is now unnecessary: the whole row is one GPU workload.
#
# Scope of what this buys: CTest enforces a resource lock among the tests of ONE
# ctest invocation. Two concurrent `ctest` processes still share the card (see
# docs/OPEN_TASKS.md §G1), so the operator rule remains "one GPU run at a time".
STAGE_LOCKS = {stage: "gpu" for stage in
               ("convert", "load", "model", "kernels", "selfcheck",
                "fsi", "code", "det", "mcp", "tool", "dec", "perf")}

# Stages whose tests build a synthetic checkpoint/tree and therefore need the
# geometry override. deviates are expressed in the manifest's target_overrides.
SYNTHETIC_ENV = "LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1"
SYNTHETIC_STAGES = ("convert", "load", "model")

# Stages that are allowed to be absent without a debt reason.
#
# `perf` is the only permanent member: a baseline is seeded only when a model
# is measured, so "absent" means "no number recorded yet", not "this model
# cannot have a number".
#
# `mcp` is NOT in this list any more (operator directive, 2026-11-28). MCP is a
# lifecycle gate with the same standing as SelfCheck/FSI/CODE/DET, not a pilot:
# every row declares the stage, every row has a target, and a row without a
# golden declares the gap. The pilot list existed for ROLLOUT, and the rollout
# finished — keeping it here would relax "an empty stage is a gap unless
# declared" for a gate that is now required.
# `tool` is NOT in this list either: TOOLSelfCheck is the unified replacement
# for the legacy single get_weather hook, and every generative row declares the
# stage. A row whose golden cannot be captured declares `golden_debt.tool`, the
# same treatment the other parity gates get.
# `dec` is the decision-model gate (DECSelfCheck: determinism/injection/routing).
# It replaces the generative selfcheck/fsi/code/det/mcp/tool surface for
# decision models; other models do not declare it.
OPTIONAL_STAGES = ("dec", "perf")

# The gate kinds tests/test_parity_gate.cpp compiles. A parity target whose
# name does not end in one of these spells a gate the driver has no branch for.
PARITY_KINDS = ("fsi", "code", "det", "mcp", "tool", "dec")

# Codec names a profile may declare. They are `PlaneCodec`'s spellings
# (libs/lsxcommon/hardware_target.h) in lower case: the mask an artifact encodes
# and the mask a manifest promises must be the same vocabulary, or the load gate
# compares two languages.
CODEC_NAMES = ("f32", "f16", "bf16", "nvfp4", "fp8", "int8", "int4")

# Verification classes (Model Ingestion Protocol). The manifest field
# `verification_class` is required and must agree with the declared gates:
#   generative_llm   -> selfcheck, fsi, code, det, mcp, tool (no dec)
#   decision_scorer  -> dec (no generative gates)
# multimodal_vlm and embedding_reranker are reserved enum values: accepted by the
# schema so future families can land without a schema migration, with no model
# stubs in code. They have no required gate set yet.
VERIFICATION_CLASSES = ("generative_llm", "decision_scorer", "multimodal_vlm",
                        "embedding_reranker")
GENERATIVE_GATES = ("selfcheck", "fsi", "code", "det", "mcp", "tool")
VERIFICATION_REQUIRED_STAGES = {
    "generative_llm": GENERATIVE_GATES,
    "decision_scorer": ("dec",),
    "multimodal_vlm": (),
    "embedding_reranker": (),
}
VERIFICATION_FORBIDDEN_STAGES = {
    "generative_llm": ("dec",),
    "decision_scorer": GENERATIVE_GATES,
    "multimodal_vlm": (),
    "embedding_reranker": (),
}

# Gates a profile records measurements for. `selfcheck` is Paris, the rest are
# the parity gates.
PROFILE_GATES = ("selfcheck", "fsi", "code", "det", "mcp", "tool", "dec")
VERIFICATION_PROFILE_GATES = {
    "generative_llm": set(GENERATIVE_GATES),
    "decision_scorer": {"dec"},
    "multimodal_vlm": set(PROFILE_GATES),
    "embedding_reranker": set(PROFILE_GATES),
}
PROFILE_STATUS = ("built", "not-built")
GATE_RESULTS = ("pass", "fail", "debt")


def kind_of(target_name):
    """`test_x_det_selfcheck` -> `det`; anything else -> the empty string."""
    for kind in PARITY_KINDS:
        if target_name.endswith("_" + kind + "_selfcheck"):
            return kind
    return ""


PERF_CASE_FMT = "perf baseline: {}"
PERF_BINARY = "test_perf_baseline"

# Every key a manifest may carry. An unknown key is an ERROR, not something to
# skip: `"selfcheck_frame_promt": true` reads as a declaration and behaves as
# `false`, which is precisely the silent-rebaseline class that docs/OPEN_TASKS.md
# G5 records. This tuple was declared but never consulted until 2026-11-07.
MODEL_FIELDS = ("model_type", "display_name", "family", "variant", "model_class",
                "verification_class",
                "model_header", "passport", "namespace", "format_tag",
                "forge_flag", "tokenizer_kind", "vault", "lifecycle_tu",
                "stages", "golden_debt", "target_overrides", "perf", "aliases",
                "resource_lock", "report", "notes",
                # Registry layout: one file per model at models/<org>/<model>.json,
                # whose PROFILES object says what each codec profile of it holds.
                "preferred_profile", "profiles",
                "auto_path_determinism", "cooperative_cancel",
                "selfcheck_frame_prompt", "selfcheck_max_gen",
                "selfcheck_bit_exact",
                # The checkpoint CLASS this row expects, read off the source's
                # config.json. A single pipeline serves several classes (measured:
                # `--gemma4dense` -> gemma4_unified and gemma4), so the expectation
                # cannot be keyed by pipeline; it belongs to the row. Omitted rows
                # are UNDECLARED, never "passing".
                "source_class",
                # Conversion knobs whose right value differs BETWEEN siblings of
                # one architecture, so it cannot live as a converter constant.
                # One converter serves both dense Gemma-4 sizes and the second
                # NVFP4 plane (the residual) costs about the size of the
                # projection set: +5.7 GB at 12B (12.0 GB total, fits a 32 GB
                # card) vs ~+17 GB at 31B (33.7 GiB, which does not). Default
                # false: forgetting to declare it costs precision, which the FSI
                # gate reports, and can never produce an unloadable tree.
                "convert_residual_plane")

# The subset that `--print-model-rows` and the compiled ModelRow carry, named by
# MANIFEST key. It is the emitter's field order, not a copy of it: `row_values`
# below is indexed by this tuple, so a field added here appears in the output and a
# field removed here disappears from it. `namespace` is carried in Python as `ns`
# (the manifest key is the user-facing name, the attribute predates the manifest).
# test_manifest_sync is what catches a field added to the C++ RowKey and not here,
# or the reverse.
ROW_FIELDS = ("model_type", "family", "variant", "model_class",
              "verification_class", "model_header",
              "passport", "namespace", "format_tag",
              # Where the model LIVES, in the store's own spelling. The store is
              # org-nested (`<root>/<org>/<model>/<profile>`), so a row that
              # carried only `vault_dir` named a directory that does not exist:
              # `<root>/phi-4` vs the real `<root>/microsoft/phi-4`. `profile` is
              # the artifact directory the suite's gates expect.
              "vault_org", "vault_dir", "vault_profile", "vault_env",
              "tokenizer_kind", "auto_path_determinism",
              "cooperative_cancel", "selfcheck_frame_prompt",
              "selfcheck_max_gen", "selfcheck_bit_exact",
              "convert_residual_plane",
              # The declared checkpoint class, emitted for the preflight's
              # "right class?" check. `nullptr` = undeclared.
              "source_class_type", "source_class_arch",
              # The flag that selects this row's converter. Emitted so a
              # refusal names the operator's own command, and so a guard can
              # prove the flag is wired (see validate_forge_flags).
              "forge_flag")


class ManifestError(Exception):
    def __init__(self, path, where, message):
        super().__init__(f"{path}{(':' + where) if where else ''}: {message}")
        self.path, self.where, self.message = path, where, message


@dataclass
class Target:
    name: str
    stage: str
    model_type: str
    source: str
    label: str
    timeout: int
    skip: bool
    env: list = field(default_factory=list)
    resource_lock: str = "gpu"
    defines: list = field(default_factory=list)
    cuda: bool = False
    form: str = "registration"   # "registration" or "helper" (lsx_add_test)
    perf_case: str = ""
    sources: tuple = ()    # extra TUs beyond the conventional one
    command: str = ""      # executable; defaults to the target name
    filter: str = ""       # Catch2 name/tag filter for a second case


@dataclass
class Manifest:
    model_type: str
    display_name: str
    family: str
    variant: str
    model_class: str
    verification_class: str
    model_header: str
    passport: str
    ns: str
    format_tag: str
    forge_flag: str
    tokenizer_kind: int
    vault_org: str
    vault_dir: str
    # The profile a gate should look for by default: `preferred_profile` from the
    # manifest, validated to be a key of `profiles`.
    vault_profile: str
    vault_env: str
    # profile name -> {"status", "artifact", "codecs", "codec_mask", "target",
    # "gates"}; the registry's answer to "what does this model hold, and how was
    # each variant measured".
    profiles: dict
    # Directory the manifest was read from, relative to models/ ("microsoft").
    # Empty for a top-level file (the self-test's temporary rows).
    rel_dir: str
    lifecycle_tu: list
    stages: dict
    golden_debt: dict
    target_overrides: dict
    perf: dict
    auto_path_determinism: bool
    cooperative_cancel: bool
    selfcheck_frame_prompt: bool
    selfcheck_max_gen: int
    selfcheck_bit_exact: bool
    # Conversion-time choice, per model: the second NVFP4 plane (the residual)
    # on every projection. See MODEL_FIELDS for why it is data and not code.
    convert_residual_plane: bool
    # The checkpoint class this row expects (config.json model_type /
    # architectures[0]). None when the row does not declare it, in which case
    # the preflight reports "undeclared" rather than passing.
    source_class_type: "str | None"
    source_class_arch: "str | None"
    resource_lock: str
    aliases: list
    report: str
    notes: str
    path: str
    root: "Path" = None

    def targets(self):
        out = []
        for stage in STAGES:
            for name in self.stages.get(stage, []):
                out.append(self._target(stage, name))
        return out

    def _target(self, stage, name):
        label, timeout, skip = STAGE_DEFAULTS[stage]
        env = [SYNTHETIC_ENV] if stage in SYNTHETIC_STAGES else []
        lock = self.resource_lock or STAGE_LOCKS[stage]
        # `fast` means host-only (no model load, no device allocation) — those
        # must stay parallel, or a 140-target sweep serialises on a lock they
        # never needed. The label is resolved AFTER the override below, so the
        # check happens there.
        # Root-relative, never cwd-relative: this runs from whatever directory
        # the build (or a ctest) happens to use.
        source = (f"{name}.cu" if (self.root / "tests" / f"{name}.cu").exists()
                  else f"{name}.cpp")
        cuda = source.endswith(".cu")
        defines = [f'LSX_SOURCE_DIR="{TOKEN_SOURCE_DIR}"']
        perf_case = ""
        if stage == "perf":
            perf = self.perf or {}
            timeout = int(perf.get("timeout", timeout))
            lock = perf.get("resource_lock", lock)
            # No LSX_PERF_VAULT_SUBDIR: the perf test resolves its artifact from
            # the registry by model_type. The old env var carried the store's
            # directory name, which is a download spelling — and the path it was
            # joined onto had no org, so every perf target looked for
            # `<source root>/<Model>` and SKIPped with the weights on disk.
            perf_case = PERF_CASE_FMT.format(self.model_type)
        ov = self.target_overrides.get(name, {})
        if stage == "perf" and ov.get("filter"):
            # A SECOND perf row for the same model. Two rows of one model are
            # keyed in perf_baselines.json by `mode` (the fast-math policy, or —
            # as here — a placement variant), but a Catch2 case title cannot be
            # reused inside one binary, and `PERF_CASE_FMT` is already taken by
            # the canonical row. So the target names its own case through
            # `filter`, which is the same field a second case over a shared
            # binary uses; the emitter passes it as COMMAND's argument.
            perf_case = ov["filter"]
        label = ov.get("label", label)
        if label == "fast" and "resource_lock" not in ov:
            lock = ""          # host-only: see the note above
        timeout = int(ov.get("timeout", timeout))
        if "skip" in ov:
            skip = bool(ov["skip"])
        if "env" in ov:
            env = list(ov["env"])
        if "resource_lock" in ov:
            lock = ov["resource_lock"]
        if "source" in ov:
            source = ov["source"]
            cuda = source.endswith(".cu")
        defines = list(ov.get("defines", defines))
        sources = tuple(ov.get("sources", ()))
        form = ov.get("form", "registration")
        command = ov.get("command", name)
        filter_ = ov.get("filter", "")
        # ── A selfcheck target pins the placement and enforces the hash ──────
        # `gates.selfcheck.logits_hash` is the DEVICE-ONLY reference (that is what
        # every hash recorded before the hybrid backend existed means, and the
        # manifest says so). Passing it to the runtime as LSX_SELFCHECK_EXPECT_HASH
        # is what turns a recorded number into a gate. `LSX_CPU_MOE=off` is a
        # PLACEMENT selector, not a speed flag: the per-GPU policy still picks
        # every kernel, and it is a no-op for the 48 rows with one placement.
        if form == "selfcheck" and "env" not in ov:
            gate = ((self.profiles or {}).get(self.vault_profile, {})
                    .get("gates", {}).get("selfcheck", {}) or {})
            if name.endswith("_selfcheck_hybrid"):
                # The host-placement target. `all-cpu` is pinned ON PURPOSE: the
                # automatic policy is residency-dependent and silently became
                # all-GPU on Nemotron Ultra (512 experts x 24 layers fit the
                # device slots), so gating "auto" would grade whatever the box
                # happens to have room for — measured 2026-12-02, Ultra auto and
                # off produce the SAME hash. Only all-cpu guarantees the host
                # path ran, which is what this target is named for.
                env = ["LSX_CPU_MOE=all-cpu", "LSX_SELFCHECK_PLACEMENT=hybrid"]
                if gate.get("logits_hash_hybrid"):
                    env.append(
                        f"LSX_SELFCHECK_EXPECT_HASH={gate['logits_hash_hybrid']}")
            elif gate.get("logits_hash"):
                # `LSX_CPU_MOE=off` is a PLACEMENT selector, not a speed flag: the
                # per-GPU policy still picks every kernel, and it is a no-op for
                # the 48 rows with one placement.
                env = ["LSX_CPU_MOE=off",
                       f"LSX_SELFCHECK_EXPECT_HASH={gate['logits_hash']}"]
        return Target(name=name, stage=stage, model_type=self.model_type,
                      source=source, label=label, timeout=timeout, skip=skip,
                      env=env, resource_lock=lock, defines=defines, cuda=cuda,
                      perf_case=perf_case, command=command, filter=filter_,
                      sources=sources, form=form)


# `LSX_SOURCE_DIR` is emitted literally; the consuming CMake passes the value.
TOKEN_SOURCE_DIR = "${PROJECT_SOURCE_DIR}"


# ── loading and validation ────────────────────────────────────────────────

def _req(doc, key, path, kind=None):
    if key not in doc:
        raise ManifestError(path, key, "required field missing")
    value = doc[key]
    if kind is not None and not isinstance(value, kind):
        raise ManifestError(path, key, f"expected {kind.__name__}")
    return value


def row_values(m) -> dict:
    """Manifest -> {manifest key: emitted value}, for ROW_FIELDS ordering."""
    return {
        "model_type": m.model_type,
        "family": m.family,
        "variant": m.variant,
        "model_class": m.model_class,
        "verification_class": m.verification_class,
        "model_header": m.model_header,
        "passport": m.passport,
        "namespace": m.ns,
        "format_tag": m.format_tag,
        "vault_org": m.vault_org,
        "vault_dir": m.vault_dir,
        "vault_profile": m.vault_profile,
        "vault_env": m.vault_env,
        "tokenizer_kind": m.tokenizer_kind,
        "auto_path_determinism": int(m.auto_path_determinism),
        "cooperative_cancel": int(m.cooperative_cancel),
        "selfcheck_frame_prompt": int(m.selfcheck_frame_prompt),
        "selfcheck_max_gen": m.selfcheck_max_gen,
        "selfcheck_bit_exact": int(m.selfcheck_bit_exact),
        "convert_residual_plane": int(m.convert_residual_plane),
        "source_class_type": m.source_class_type,
        "source_class_arch": m.source_class_arch,
        "forge_flag": m.forge_flag,
    }


def load_one(path: Path) -> Manifest:
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ManifestError(path.name, f"line {exc.lineno}", f"invalid JSON: {exc.msg}")

    unknown_keys = sorted(set(doc) - set(MODEL_FIELDS))
    if unknown_keys:
        raise ManifestError(
            path.name, unknown_keys[0],
            f"unknown field(s) {unknown_keys}; a misspelled declaration is "
            f"silently ignored, so this is an error. known: {list(MODEL_FIELDS)}")

    # A `source_class` that is not an object, or that carries a key this loader
    # does not read, would silently become "undeclared" while looking declared.
    source_class = doc.get("source_class")
    if source_class is not None:
        if not isinstance(source_class, dict):
            raise ManifestError(path.name, "source_class",
                                f"source_class must be an object, got "
                                f"{type(source_class).__name__}")
        unknown = set(source_class) - {"model_type", "architectures"}
        if unknown:
            raise ManifestError(
                path.name, "source_class",
                f"source_class has unknown key(s) {sorted(unknown)}; "
                f"known: ['architectures', 'model_type']")

    stages = _req(doc, "stages", path.name, dict)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ManifestError(path.name, "stages",
                            f"unknown stage(s) {sorted(unknown)}; "
                            f"known: {list(STAGES)}")
    for stage, names in stages.items():
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ManifestError(path.name, f"stages.{stage}",
                                "expected a list of target names")

    vault = _req(doc, "vault", path.name, dict)
    model_type = _req(doc, "model_type", path.name, str)
    verification_class = _req(doc, "verification_class", path.name, str)
    if verification_class not in VERIFICATION_CLASSES:
        raise ManifestError(
            path.name, "verification_class",
            f"unknown verification_class {verification_class!r}; known: "
            f"{list(VERIFICATION_CLASSES)}")

    expected_env = "LSX_TEST_" + re.sub(r"[.\-]", "_", model_type).upper() + "_ROOT"
    profiles, preferred_profile = parse_profiles(doc, path.name)
    org = vault.get("org")
    if not isinstance(org, str) or not org.strip():
        raise ManifestError(
            path.name, "vault.org",
            f"vault.org must be the store's org segment for "
            f"{vault.get('dir')!r} "
            f"(e.g. 'microsoft'), got {org!r} — the store is org-nested, so a "
            f"row without one names <root>/<model>, a path no `ls` shows")

    if vault.get("env") != expected_env:
        raise ManifestError(
            path.name, "vault.env",
            f"vault.env must be {expected_env} (derived from model_type), "
            f"got {vault.get('env')!r}")

    return Manifest(
        model_type=model_type,
        display_name=doc.get("display_name", model_type),
        family=_req(doc, "family", path.name, str),
        variant=doc.get("variant"),
        model_class=_req(doc, "model_class", path.name, str),
        verification_class=verification_class,
        model_header=_req(doc, "model_header", path.name, str),
        passport=_req(doc, "passport", path.name, str),
        ns=_req(doc, "namespace", path.name, str),
        format_tag=doc.get("format_tag", ""),
        forge_flag=doc.get("forge_flag", ""),
        source_class_type=(doc.get("source_class") or {}).get("model_type"),
        source_class_arch=(doc.get("source_class") or {}).get("architectures"),
        tokenizer_kind=int(doc.get("tokenizer_kind", 0)),
        vault_org=org,
        vault_dir=_req(vault, "dir", path.name + ":vault", str),
        # Optional in the FILE, resolved here so a row cannot carry an empty
        # profile: `nvfp4` is what an empty `--codec-profile` produces
        # (`CodecProfileName(kDefault)`, codec_profiles.cpp), i.e. the profile a
        # row's gates look for unless the row says otherwise.
        vault_profile=preferred_profile,
        vault_env=vault["env"],
        profiles=profiles,
        lifecycle_tu=list(doc.get("lifecycle_tu", [])),
        stages=stages,
        golden_debt=dict(doc.get("golden_debt", {})),
        target_overrides=dict(doc.get("target_overrides", {})),
        perf=dict(doc.get("perf", {})),
        resource_lock=doc.get("resource_lock", ""),
        aliases=list(doc.get("aliases", [])),
        auto_path_determinism=bool(doc.get("auto_path_determinism", False)),
        cooperative_cancel=bool(doc.get("cooperative_cancel", False)),
        selfcheck_frame_prompt=bool(doc.get("selfcheck_frame_prompt", False)),
        selfcheck_max_gen=int(doc.get("selfcheck_max_gen", 2)),
        selfcheck_bit_exact=bool(doc.get("selfcheck_bit_exact", True)),
        convert_residual_plane=bool(doc.get("convert_residual_plane", False)),
        report=doc.get("report", ""),
        notes=doc.get("notes", ""),
        path=path.name,
        root=_repo_root(path),
        rel_dir=(path.parent.name if path.parent.name != "models" else ""),
    )


def parse_profiles(doc, where):
    """Validate a manifest's `profiles` object; return (profiles, preferred).

    The registry describes a model as a SET of codec profiles, each an artifact
    with its own codecs and its own measured gate results:

        "profiles": {
          "nvfp4":       {"status": "built", "artifact": {...}, "codecs": [...],
                          "codec_mask": 34, "target": "nvidia:sm_120",
                          "gates": {"selfcheck": {...}, "fsi": {...}, ...}},
          "bf16":        {"status": "not-built"}
        }

    Two rules carry the weight:

      * a profile's metrics are EVIDENCE, so `status: built` requires a real
        artifact recording (a sha256 digest and a positive size). Metrics
        without an artifact would claim a measurement of a tree that does not
        exist — the exact failure that let a deleted tree keep a green verdict.
      * a `not-built` profile may not carry codecs, artifact or gate metrics at
        all, for the same reason in reverse: a declaration of absence is honest,
        a declaration of absence carrying passes is not.

    An unknown key is an error rather than ignored, like every other manifest
    field (`selfcheck_frame_promt` is the precedent).
    """
    raw = doc.get("profiles")
    if not isinstance(raw, dict) or not raw:
        raise ManifestError(
            where, "profiles",
            "a model declares at least one codec profile under 'profiles' "
            "(e.g. {\"nvfp4\": {\"status\": \"not-built\"}}); an empty or "
            "missing block describes no artifact at all")
    preferred = doc.get("preferred_profile")
    if not isinstance(preferred, str) or preferred not in raw:
        raise ManifestError(
            where, "preferred_profile",
            f"preferred_profile must name a key of profiles "
            f"({sorted(raw)}), got {preferred!r}")

    allowed = {"status", "artifact", "codecs", "codec_mask", "target", "gates",
               "notes"}
    out = {}
    for name, body in raw.items():
        if not isinstance(body, dict):
            raise ManifestError(where, f"profiles.{name}",
                                "expected an object")
        unknown = set(body) - allowed
        if unknown:
            raise ManifestError(
                where, f"profiles.{name}",
                f"unknown field(s) {sorted(unknown)}; known: {sorted(allowed)}")
        status = body.get("status", "not-built")
        if status not in PROFILE_STATUS:
            raise ManifestError(
                where, f"profiles.{name}.status",
                f"status must be one of {list(PROFILE_STATUS)}, got {status!r}")
        entry = {"status": status}

        if status == "not-built":
            carried = [k for k in ("artifact", "codecs", "codec_mask", "target",
                                   "gates") if k in body]
            if carried:
                raise ManifestError(
                    where, f"profiles.{name}",
                    f"a not-built profile cannot carry {carried}: metrics and "
                    f"codecs are evidence of an artifact, and claiming them for "
                    f"one that was never built is a fabricated verdict. Drop "
                    f"them or set status to 'built'.")
            if body.get("notes"):
                entry["notes"] = body["notes"]
            out[name] = entry
            continue

        art = body.get("artifact")
        if not isinstance(art, dict):
            raise ManifestError(
                where, f"profiles.{name}.artifact",
                "a built profile records its artifact ({sha256, bytes, ...})")
        dig = art.get("sha256")
        if not isinstance(dig, str) or len(dig) != 64 or \
                any(c not in "0123456789abcdef" for c in dig):
            raise ManifestError(
                where, f"profiles.{name}.artifact.sha256",
                f"artifact.sha256 must be 64 lower-case hex characters, got "
                f"{dig!r} — the digest is what pins a verdict to a tree")
        size = art.get("bytes")
        if not isinstance(size, int) or size <= 0:
            raise ManifestError(
                where, f"profiles.{name}.artifact.bytes",
                f"artifact.bytes must be a positive integer, got {size!r}")
        entry["artifact"] = dict(art)

        codecs = body.get("codecs")
        if not isinstance(codecs, list) or not codecs:
            raise ManifestError(
                where, f"profiles.{name}.codecs",
                "a built profile lists the plane codecs it contains")
        bad = [c for c in codecs if c not in CODEC_NAMES]
        if bad:
            raise ManifestError(
                where, f"profiles.{name}.codecs",
                f"unknown codec(s) {bad}; known: {list(CODEC_NAMES)}")
        entry["codecs"] = list(codecs)

        if "codec_mask" in body:
            mask = body["codec_mask"]
            if not isinstance(mask, int) or mask <= 0:
                raise ManifestError(
                    where, f"profiles.{name}.codec_mask",
                    f"codec_mask must be a positive integer bitmask, got {mask!r}")
            entry["codec_mask"] = mask
        if not isinstance(body.get("target"), str) or not body["target"]:
            raise ManifestError(
                where, f"profiles.{name}.target",
                "a built profile names the hardware target it was built for "
                "(e.g. 'nvidia:sm_120')")
        entry["target"] = body["target"]

        gates = body.get("gates", {})
        if not isinstance(gates, dict):
            raise ManifestError(where, f"profiles.{name}.gates",
                                "expected an object of gate -> measurement")
        bad_gates = set(gates) - set(PROFILE_GATES)
        if bad_gates:
            raise ManifestError(
                where, f"profiles.{name}.gates",
                f"unknown gate(s) {sorted(bad_gates)}; known: {list(PROFILE_GATES)}")
        clean_gates = {}
        for gate, m in gates.items():
            if not isinstance(m, dict):
                raise ManifestError(where, f"profiles.{name}.gates.{gate}",
                                    "expected an object")
            res = m.get("result")
            if res not in GATE_RESULTS:
                raise ManifestError(
                    where, f"profiles.{name}.gates.{gate}.result",
                    f"result must be one of {list(GATE_RESULTS)}, got {res!r}")
            if "date" not in m:
                raise ManifestError(
                    where, f"profiles.{name}.gates.{gate}",
                    "a measurement records the date it was taken")
            clean_gates[gate] = dict(m)
        entry["gates"] = clean_gates

        # ── a recorded selfcheck verdict must be checkable ──────────────────
        # `built` + `selfcheck: pass` without a logits_hash is a verdict no
        # target can reproduce: the hash is what the selfcheck target passes to
        # the runtime as LSX_SELFCHECK_EXPECT_HASH. A profile that genuinely has
        # no hash declares `result: debt` WITH a reason, per profile — never via
        # the model-level `golden_debt`, which is keyed by stage and would also
        # excuse this profile's siblings.
        sc = clean_gates.get("selfcheck")
        if sc is not None and sc.get("result") == "pass":
            for field, what in (("logits_hash", "reference (device-only)"),
                                ("logits_hash_hybrid", "host-placement")):
                got = sc.get(field)
                if got is None:
                    if field == "logits_hash_hybrid":
                        continue          # optional: most models have one placement
                    raise ManifestError(
                        where, f"profiles.{name}.gates.selfcheck.{field}",
                        "built profile without a logits_hash — record the "
                        "device-only reference hash the selfcheck target will "
                        "enforce, or declare this profile's selfcheck as "
                        "result 'debt' with the reason")
                if not isinstance(got, str) or len(got) != 16 or \
                        any(c not in "0123456789abcdef" for c in got):
                    raise ManifestError(
                        where, f"profiles.{name}.gates.selfcheck.{field}",
                        f"{what} logits hash must be 16 lower-case hex "
                        f"characters, got {got!r}")
        if body.get("notes"):
            entry["notes"] = body["notes"]
        out[name] = entry
    return out, preferred


def _repo_root(path: Path) -> Path:
    """The repository root for a manifest at models/<org>/<model>.json.

    `path.parent.parent` was correct while the registry was flat
    (`models/<model>.json`) and silently became `models/` the moment the files
    moved under their org: every passport/source lookup then resolved against
    the registry directory, and the base row failed with "no source for target".
    Walking up to the directory that owns `models/` cannot drift with depth.
    """
    for parent in path.resolve().parents:
        if (parent / "models").is_dir() and (parent / "tools").is_dir():
            return parent
    return path.parent.parent


def registry_path_error(m) -> str:
    """Rule 0: the registry is NESTED BY ORG.

    A row lives at `models/<vault.org>/<vault.dir>.json` — the same spelling the
    source and artifact stores use (`<root>/<org>/<model>`), so a reader can move
    between the registry and a `ls` of the store without translating names. A row
    whose path disagrees with its own `vault` block describes a location no `ls`
    shows, and the next reader has to guess which of the two is true.

    Returns the violation, or "" when the row is where it says it is. Dotfile
    stems are exempt: the self-test writes temporary rows at `models/` root.
    """
    if m.path.startswith("."):
        return ""
    want = f"{m.vault_dir}.json"
    if m.rel_dir == m.vault_org and m.path == want:
        return ""
    found = f"models/{m.rel_dir + '/' if m.rel_dir else ''}{m.path}"
    return (f"registry path does not match its vault block: expected "
            f"models/{m.vault_org}/{want}, found {found}")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def validate(manifests, root: Path, partial: bool = False,
             strict_orphans: bool = False):
    """Filesystem and cross-model checks.

    Returns (errors, warnings). Errors block every emitter; warnings do not.
    The orphan scan is a warning while manifests are authored in clusters and
    an error under `--check`, which is what ships and what the sync test runs.
    """
    errors = []
    warnings = []
    src = root / "libs" / "lsxcommon" / "src"

    # A host-placement hash must be reproducible by a target. The seam itself is
    # not detectable cheaply from here (Ultra reaches cpu_moe_hybrid.h through
    # nemotron_moe_ultra_inference.h, the 708B through its pipeline header, and a
    # name-matching heuristic got both wrong), so the rule is the declaration that
    # makes the hash checkable: a model with `logits_hash_hybrid` must declare a
    # `_selfcheck_hybrid` target. If it has no host path, that target cannot
    # reproduce the hash and goes red — which is a report, not silence.

    def add(m, where, msg):
        errors.append(f"{m.path}:{where}: {msg}")

    for m in manifests:
        # rule 0: the registry is NESTED BY ORG — a row lives at
        # models/<vault.org>/<vault.dir>.json, the same spelling the source and
        # artifact stores use. A row whose path disagrees with its own `vault`
        # block describes a location no `ls` shows, and the next reader has to
        # guess which of the two is true.
        path_err = registry_path_error(m)
        if path_err:
            add(m, "vault", path_err)

        # rule 1b: a host-placement hash needs a target that can check it
        vclass = m.verification_class
        allowed_profile_gates = VERIFICATION_PROFILE_GATES.get(
            vclass, set(PROFILE_GATES))
        for pname, body in (m.profiles or {}).items():
            for gate in (body.get("gates") or {}):
                if gate not in allowed_profile_gates:
                    add(m, f"profiles.{pname}.gates.{gate}",
                        f"gate '{gate}' is not declared by verification_class "
                        f"{vclass} (allowed: "
                        f"{', '.join(sorted(allowed_profile_gates))})")
            if (vclass == "decision_scorer" and body.get("status") == "built"
                    and "dec" not in (body.get("gates") or {})):
                add(m, f"profiles.{pname}.gates",
                    "verification_class decision_scorer requires a 'dec' gate "
                    "measurement in every built profile")
            sc = ((body.get("gates") or {}).get("selfcheck")) or {}
            if not sc.get("logits_hash_hybrid"):
                continue
            declared = [t for t in m.stages.get("selfcheck", [])
                        if t.endswith("_selfcheck_hybrid")]
            if not declared:
                add(m, f"profiles.{pname}.gates.selfcheck.logits_hash_hybrid",
                    "a host-placement hash needs a _selfcheck_hybrid target to "
                    "reproduce it; declare one in stages.selfcheck or drop the "
                    "hash")

        # rule 2: the verification class owns its gate set. No model-name
        # heuristic: generative_llm requires selfcheck/fsi/code/det/mcp and
        # forbids dec; decision_scorer requires dec and forbids the generative
        # gates. Every other lifecycle stage is covered or its absence is debt.
        required = VERIFICATION_REQUIRED_STAGES.get(vclass, ())
        forbidden = VERIFICATION_FORBIDDEN_STAGES.get(vclass, ())
        for stage in required:
            if not m.stages.get(stage):
                add(m, f"stages.{stage}",
                    f"verification_class {vclass} requires gate stage "
                    f"'{stage}'")
        for stage in forbidden:
            if m.stages.get(stage):
                add(m, f"stages.{stage}",
                    f"stage '{stage}' is not valid for verification_class "
                    f"{vclass} (required: {', '.join(required) or 'none'})")
        class_owned = set(required) | set(forbidden)
        for stage in STAGES:
            if stage in class_owned:
                continue
            names = m.stages.get(stage, [])
            if (not names and stage not in m.golden_debt
                    and stage not in OPTIONAL_STAGES):
                add(m, f"stages.{stage}",
                    f"gap without debt: stage '{stage}' is empty and no "
                    f"golden_debt.{stage} reason is declared")

        # rule 4: the passport exists, declares the owning namespace and
        # carries the same verification class as the manifest.
        passport = root / m.passport
        if not passport.is_file():
            add(m, "passport", f"passport not found: {m.passport}")
        else:
            text = strip_comments(passport.read_text(errors="replace"))
            last = m.ns.split("::")[-1]
            # Namespaced passports declare `namespace <last>`; the dense qwen
            # passports are CLASS-scoped and declare the model class instead
            # (test_model_independence_guard documents both forms).
            declared = (re.search(r"\bnamespace\s+" + re.escape(last) + r"\b", text)
                        or re.search(r"\b(class|struct)\s+" + re.escape(last) + r"\b",
                                     text))
            if not declared:
                add(m, "namespace",
                    f"passport {m.passport} declares neither 'namespace {last}' "
                    f"nor 'class {last}'")
            enum_name = {
                "generative_llm": "kGenerativeLlm",
                "decision_scorer": "kDecisionScorer",
                "multimodal_vlm": "kMultimodalVlm",
                "embedding_reranker": "kEmbeddingReranker",
            }.get(m.verification_class)
            if enum_name is not None:
                if "kVerificationKind" not in text:
                    add(m, "verification_class",
                        f"passport {m.passport} does not declare "
                        f"kVerificationKind (manifest verification_class "
                        f"{m.verification_class})")
                elif not re.search(
                        r"kVerificationKind\s*=\s*[\w:]*::" +
                        re.escape(enum_name) + r"\b", text):
                    add(m, "verification_class",
                        f"passport {m.passport} declares a kVerificationKind "
                        f"that differs from verification_class "
                        f"{m.verification_class} ({enum_name})")

        # rule 5: the model class exists and its kType resolves to this
        # model_type. Two legitimate spellings: a literal, or an assignment from
        # the passport's own frozen constant (4 of 35 models use the latter).
        # model_header is spelled relative to libs/lsxcommon/src (kPassports
        # convention), so "../include/lsxcommon/x.h" resolves inside the library.
        header = (src / m.model_header).resolve()
        if not header.is_file():
            add(m, "model_header", f"model_class not found in src: {m.model_header}")
        else:
            text = strip_comments(header.read_text(errors="replace"))
            if not re.search(r"\b(class|struct)\s+" + re.escape(m.model_class) + r"\b",
                             text):
                add(m, "model_class",
                    f"model_class not found in src: {m.model_class} "
                    f"(not declared in {m.model_header})")
        ktype, ktype_from = None, None
        for cand in sorted(src.glob("*.cpp")) + sorted(src.glob("*.h")):
            body = cand.read_text(errors="replace")
            hit = re.search(
                re.escape(m.model_class) + r"\s*::\s*kType\s*=\s*\"([^\"]*)\"",
                body)
            if hit:
                ktype, ktype_from = hit.group(1), cand.name
                break
            hit = re.search(
                re.escape(m.model_class) + r"\s*::\s*kType\s*=\s*[\w:]*::(\w+)\s*;",
                body)
            if hit:
                # resolve the constant it aliases, in the passport first
                const = hit.group(1)
                for scope in (passport, *sorted(src.glob("*.h"))):
                    if not scope.is_file():
                        continue
                    res = re.search(
                        r"\b" + re.escape(const) + r"\s*(?:\[[^\]]*\])?\s*=\s*\"([^\"]*)\"",
                        scope.read_text(errors="replace"))
                    if res:
                        ktype, ktype_from = res.group(1), f"{cand.name}->{scope.name}"
                        break
                if ktype:
                    break
        if ktype is None:
            add(m, "model_class", f"model_class not found in src: {m.model_class} "
                                  f"has no resolvable kType (literal or passport alias)")
        elif ktype != m.model_type:
            add(m, "model_class",
                f"model_class {m.model_class} declares kType {ktype!r} "
                f"(via {ktype_from}), manifest says {m.model_type!r}")

        # rule 14: the declared selfcheck probe must be a probe.
        # These three fields decide the recorded logits_hash (final_logits is the
        # LAST decode step, the math mode decides its bits, framing decides the
        # ids), so a typo in one is a silent re-baseline of the one number the
        # matrix calls bit-exact evidence. `selfcheck_max_gen` is range-checked
        # because 0 would generate nothing and 100000 would need an hour.
        if not 2 <= m.selfcheck_max_gen <= 4096:
            add(m, "selfcheck_max_gen",
                f"selfcheck_max_gen={m.selfcheck_max_gen} outside 2..4096 "
                f"(a probe needs at least one token after the first)")

        # rule 13: a declared report must exist. docs/MODELS.md links it, so a
        # typo would be a dead "see the report" for every reader.
        if m.report and not (root / m.report).is_file():
            add(m, "report", f"report not found: {m.report}")

        # rule 14: the store's directory is named once, in `vault.dir`.
        # `perf.vault_subdir` was a second spelling of it, and the perf test
        # joined that spelling onto the SOURCE root — without the org, so every
        # perf target searched `<root>/<Model>`, which never exists, and SKIPped
        # with the weights on disk under `<root>/<org>/<Model>`. The test now
        # resolves its artifact from `model_type`; a row that still declares the
        # field is a row nobody has re-read.
        if "vault_subdir" in m.perf:
            add(m, "perf.vault_subdir",
                "the store directory is named by `vault.dir`; this second "
                "spelling built a path without the org — remove it")

        # rule 6: every stage target resolves to a source file
        for t in m.targets():
            if t.stage == "perf":
                if not (root / "tests" / f"{PERF_BINARY}.cpp").is_file():
                    add(m, "stages.perf", f"no source for target {t.name} "
                                          f"({PERF_BINARY}.cpp missing)")
                continue
            if t.form == "selfcheck":
                if not (root / "tests" / "test_selfcheck_driver.cpp").is_file():
                    add(m, f"stages.{t.stage}",
                        f"no source for target {t.name}: "
                        f"test_selfcheck_driver.cpp missing")
                continue
            if t.form == "parity":
                # One shared driver TU serves every model's FSI/CODE/DET/MCP gate.
                # The kind is a compile-time constant in that driver, so a typo
                # here is a build error in every model's target rather than a
                # manifest error — check it where the manifest is validated.
                if kind_of(t.name) not in PARITY_KINDS:
                    add(m, f"stages.{t.stage}",
                        f"target {t.name}: unknown parity kind "
                        f"{kind_of(t.name)!r} (must be one of "
                        f"{', '.join(PARITY_KINDS)})")
                # `kind` in target_overrides used to be declared 143 times and
                # read by nothing — the written-never-read rot the index audit
                # condemned, inside the registry that issues the audit. It is
                # load-bearing now: it must agree with the target's name and with
                # the stage that claims the target, so a row cannot declare
                # `"kind": "det"` for a `_mcp_selfcheck` target and have the
                # disagreement surface only as a confusing gate failure.
                declared_kind = m.target_overrides.get(t.name, {}).get("kind")
                if declared_kind is not None:
                    named = kind_of(t.name)
                    if declared_kind != named:
                        add(m, f"target_overrides.{t.name}",
                            f"kind {declared_kind!r} disagrees with the target "
                            f"name (which says {named or 'no kind'!r})")
                # And the STAGE the row claims it under: `stages.mcp` naming a
                # `_det_selfcheck` target would run the DET gate, pass, and
                # report MCP coverage — the "green cell that measures something
                # else" failure this registry exists to make impossible.
                if kind_of(t.name) and kind_of(t.name) != t.stage:
                    add(m, f"stages.{t.stage}",
                        f"target {t.name} is a '{kind_of(t.name)}' gate but is "
                        f"claimed by the '{t.stage}' stage")
                if not (root / "tests" / "test_parity_gate.cpp").is_file():
                    add(m, f"stages.{t.stage}",
                        f"no source for target {t.name}: test_parity_gate.cpp "
                        f"missing")
                continue
            if t.command != t.name or t.filter:
                # A second Catch2 case over an existing binary (perf rows,
                # "[tool]*" cases): the source is the command's, not its own.
                if not (root / "tests" / f"{t.command}.cpp").is_file() and \
                   not (root / "tests" / f"{t.command}.cu").is_file():
                    add(m, f"stages.{t.stage}",
                        f"no source for target {t.name}: shared binary "
                        f"{t.command} has no test source")
                continue
            if not (root / "tests" / t.source).is_file():
                add(m, f"stages.{t.stage}",
                    f"no source for target {t.name}: tests/{t.source} does not exist")

    if not partial:
        seen_type, seen_ns, fam_variant, seen_vault = {}, {}, {}, {}
        for m in manifests:
            if m.model_type in seen_type:
                errors.append(f"{m.path}: model_type {m.model_type!r} duplicated "
                              f"by {seen_type[m.model_type]}")
            seen_type[m.model_type] = m.path
            if m.ns in seen_ns:
                errors.append(f"{m.path}: namespace {m.ns!r} already owned by "
                              f"{seen_ns[m.ns]} (rule 9: unique per model)")
            seen_ns[m.ns] = m.path
            key = (m.family, m.variant)
            if m.variant and key in fam_variant:
                errors.append(f"{m.path}: family {m.family!r} variant "
                              f"{m.variant!r} duplicated by {fam_variant[key]}")
            fam_variant[key] = m.path
            # rule 12: an alias is a case-folded spelling of the vault directory
            # (that is what path auto-detection produces), never a second name.
            for alias in m.aliases:
                if alias != m.vault_dir.lower():
                    errors.append(
                        f"{m.path}: alias {alias!r} is not the lower-cased "
                        f"vault directory {m.vault_dir.lower()!r}")
            # rule 10: one vault directory per model. Two models pointing at the
            # same tree means one of them silently loads the other's weights.
            if m.vault_dir in seen_vault:
                errors.append(
                    f"{m.path}: vault.dir {m.vault_dir!r} already used by "
                    f"{seen_vault[m.vault_dir]} (one tree cannot be two models)")
            seen_vault[m.vault_dir] = m.path
        (errors if strict_orphans else warnings).extend(
            check_orphans(manifests, root))
        (errors if strict_orphans else warnings).extend(
            check_matrix(manifests, root))
        errors.extend(check_doc_budget(manifests))
    return errors, warnings


def claimed_targets(manifests):
    """Target names AND the TUs they build: a second source of an existing
    target (test_kimi_pro_constants.cpp in test_kimi_k3_constants) is claimed."""
    names = set()
    for m in manifests:
        for stage in STAGES:
            for target in m.stages.get(stage, []):
                names.add(target)
                for src in m.target_overrides.get(target, {}).get("sources", ()):
                    names.add(Path(src).stem)
    return names


DOC_SECTION_BUDGET = 15      # lines
# and characters: 15 long lines are not a catalogue. Raised 900 -> 1100 on
# 2026-12-02 when the three int8-w8a16 trees were registered: a model may now
# carry THREE codec profiles (bf16 + nvfp4 + int8-w8a16), and each one's phrase
# in the `store` line is auditable evidence (target, codecs, digest prefix, gate
# tally), not narrative. The purpose of this budget - keep a per-model essay out
# of the catalogue - is still enforced by the LINE budget and by the fact that
# `notes`/debt reasons stay short; Cosmos3-Edge is the widest row at 990 and the
# next profile added to it is what should trigger a review of the emit format
# itself, not another raise. Raised 1100 -> 1120 on 2026-12-22 when TOOLSelfCheck
# became a REQUIRED lifecycle gate: every generative row now carries a `tool:
# yes` stage phrase, which is registry evidence (the stage exists), not narrative.
DOC_SECTION_CHARS = 1120


def check_doc_budget(manifests):
    """One model's section must fit in DOC_SECTION_BUDGET lines.

    docs/MODELS.md is a catalogue, not a second AGENTS.md: the whole point of
    moving the narrative out of AGENTS.md was that a per-model essay grows without
    bound. The budget is enforced on the EMITTED text, so a long `notes` or a long
    debt reason fails generation instead of quietly inflating the file.
    """
    problems = []
    for m in manifests:
        section = emit_model_section(m, {}).rstrip("\n")
        lines = len(section.splitlines())
        if lines > DOC_SECTION_BUDGET:
            problems.append(
                f"{m.path}: docs/MODELS.md section is {lines} lines "
                f"(budget {DOC_SECTION_BUDGET}) - shorten `notes`/`golden_debt`; "
                f"the detail belongs in the model report")
        elif len(section) > DOC_SECTION_CHARS:
            # A single 600-char note is one line and an essay at once.
            problems.append(
                f"{m.path}: docs/MODELS.md section is {len(section)} characters "
                f"(budget {DOC_SECTION_CHARS}) - shorten `notes`/`golden_debt`; "
                f"the detail belongs in the model report")
    return problems


def check_orphans(manifests, root: Path):
    """Every model test file is claimed by a manifest (Review Focus #1)."""
    claimed = claimed_targets(manifests)
    allowed = set(non_model_tests(root))
    errors = []
    for path in sorted((root / "tests").glob("test_*.cpp")) + \
            sorted((root / "tests").glob("test_*.cu")):
        stem = path.stem
        if stem in claimed or stem in allowed:
            continue
        errors.append(f"tests/{path.name}: unclaimed model test file - no manifest "
                      f"lists {stem!r} in a stage (add it, or add it to "
                      f"NON_MODEL_TESTS)")
    return errors


FORGE_FLAG_RE = re.compile(r"^--[A-Za-z0-9_]+$")


def declared_binary_flags(apps_dir: Path) -> set[str]:
    """Every `ABSL_FLAG(bool, <name>, ...)` the lsxforge sources declare."""
    declared: set[str] = set()
    for src in (apps_dir / "lsxforge" / "src").glob("*.cpp"):
        for m in re.finditer(r"ABSL_FLAG\(\s*bool\s*,\s*(\w+)", src.read_text()):
            declared.add("--" + m.group(1))
    return declared


def selected_family_flags(apps_dir: Path) -> set[str]:
    """Every flag the CLI's family table turns into a converter selection.

    `declared_binary_flags` answers "does this flag exist?". That is not enough:
    a flag can be declared and never reach the selector, in which case the run
    exits "no family flag" and the row's documented command is broken while every
    text check passes. `kFamilies` in `cli.cpp` is the single statement of which
    flags select a converter (`any_action` is derived from it), so membership
    there is the property that actually matters.
    """
    source = (apps_dir / "lsxforge" / "src" / "cli.cpp").read_text()
    wired: set[str] = set()
    # Route 1: the kFamilies table, which the family loop and `any_action` both
    # read. Every field there is `flags.<name>` and every flag is `--<name>`.
    start = source.find("kFamilies = {")
    end = source.find("};", start) if start >= 0 else -1
    if end >= 0:
        wired |= {"--" + name for name in
                  re.findall(r'\{"--([A-Za-z0-9_]+)"', source[start:end])}
    # Route 2: the explicit `if (flags.<name>) return {Pipeline::k...}` chain
    # above the table. The deepseek flags are selected there (they are repack and
    # family-conversion entry points, not entries in the family table), and
    # leaving them out reported four correctly wired rows as broken. The pattern
    # demands the SELECTION, not a bare mention: `flags.x` also appears in the
    # `any_action` expression and in `main.cpp`'s flag plumbing, either of which
    # would pass a flag that selects nothing.
    for m in re.finditer(r"if\s*\(\s*flags\.(\w+)\s*\)\s*return\s*\{\s*"
                         r"Pipeline::", source):
        wired.add("--" + m.group(1))
    return wired


def validate_forge_flags(manifests, apps_dir: Path) -> list[str]:
    """Every forge_flag must name a flag the binary declares.

    Text-level on purpose: the alternative is 50 hand-written flag-to-field
    mappings in a C++ test, which is a second list of the same truth. Wiring
    (does the flag reach a converter?) is test_lsxforge_cli's job; existence is
    this function's.
    """
    declared = declared_binary_flags(apps_dir)
    selected = selected_family_flags(apps_dir)
    problems = []
    for m in manifests:
        if not m.forge_flag:
            problems.append(f"{m.model_type}: forge_flag is empty")
        elif not FORGE_FLAG_RE.match(m.forge_flag):
            problems.append(
                f"{m.model_type}: forge_flag {m.forge_flag!r} is not '--name'")
        elif m.forge_flag not in declared:
            problems.append(
                f"{m.model_type}: forge_flag {m.forge_flag} is not an "
                f"ABSL_FLAG(bool) in apps/lsxforge/src")
        elif m.forge_flag not in selected:
            problems.append(
                f"{m.model_type}: forge_flag {m.forge_flag} is declared but "
                f"absent from the kFamilies table in apps/lsxforge/src/cli.cpp, "
                f"so it selects no converter")
    return problems


def print_forge_flags(manifests) -> int:
    for m in sorted(manifests, key=lambda r: r.model_type):
        print(f"{m.model_type}\t{m.forge_flag}")
    return 0


def verify_source_classes(manifests, source_root: Path) -> int:
    """Every declared source_class must match the checkpoint it names.

    A row that omits the field is reported as UNDECLARED, not as passing: an
    unverifiable claim and a verified one must not look alike. A row whose
    checkpoint is absent is reported as UNVERIFIABLE for the same reason. When
    a config.json IS mounted, omitting the declaration is a failure: the
    evidence is there, so the row has to be filled in rather than silently
    growing the undeclared set.
    """
    bad, undeclared, unverifiable, undeclared_with_config, ok = [], [], [], [], 0
    for m in manifests:
        cfg = source_root / m.vault_org / m.vault_dir / "config.json"
        if not (m.source_class_type or m.source_class_arch):
            if cfg.is_file():
                undeclared_with_config.append(m.model_type)
            else:
                undeclared.append(m.model_type)
            continue
        if not cfg.is_file():
            # A checkpoint in a non-HF layout (Mistral ships params.json +
            # tekken.json, no config.json) cannot be verified by this check, and
            # must not look like a pass.
            unverifiable.append(m.model_type)
            continue
        doc = json.loads(cfg.read_text())
        got_type = doc.get("model_type", "")
        got_arch = (doc.get("architectures") or [""])[0]
        row_bad = []
        if m.source_class_type and got_type != m.source_class_type:
            row_bad.append(f"{m.model_type}: model_type {got_type!r} != declared "
                           f"{m.source_class_type!r}")
        if m.source_class_arch and got_arch != m.source_class_arch:
            row_bad.append(f"{m.model_type}: architectures[0] {got_arch!r} != "
                           f"declared {m.source_class_arch!r}")
        if row_bad:
            bad.extend(row_bad)          # counted per ROW, not per field
        else:
            ok += 1
    print(f"source_class: ok={ok} undeclared={len(undeclared)} "
          f"unverifiable={len(unverifiable)} "
          f"undeclared_with_config={len(undeclared_with_config)} "
          f"mismatched={len(bad)}")
    for name in undeclared:
        print(f"  UNDECLARED {name}", file=sys.stderr)
    for name in unverifiable:
        print(f"  UNVERIFIABLE {name}", file=sys.stderr)
    for name in undeclared_with_config:
        print(f"  UNDECLARED_WITH_CONFIG {name}: config.json is mounted, so "
              f"declare source_class rather than adding baseline debt",
              file=sys.stderr)
    for line in bad:
        print(f"  MISMATCH {line}", file=sys.stderr)
    return 1 if bad or undeclared_with_config else 0


SOURCE_CLASS_BASELINE_FILE = "source_class_baseline.json"


class SourceClassBaselineError(Exception):
    pass


def load_source_class_baseline(root: Path) -> dict[str, str]:
    """The dated set of rows allowed to have no source_class yet.

    This is the same two-direction mechanism as `store_drift.json`, but keyed by
    model_type: a NEW undeclared row fails, and a row that gains its declaration
    makes its baseline entry stale. The file is deliberately exact-set — a
    growing count with no diff is the failure mode this closes.
    """
    path = root / "tools" / SOURCE_CLASS_BASELINE_FILE
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SourceClassBaselineError(f"{path}: {e}") from e
    if not isinstance(doc, dict) or not isinstance(doc.get("entries"), list):
        raise SourceClassBaselineError(
            f"{path}: expected an object with an 'entries' list")
    unknown_top = set(doc) - {"_note", "entries"}
    if unknown_top:
        raise SourceClassBaselineError(
            f"{path}: unknown field(s) {sorted(unknown_top)}")
    out = {}
    for i, raw in enumerate(doc["entries"]):
        where = f"{path}: entries[{i}]"
        if not isinstance(raw, dict):
            raise SourceClassBaselineError(f"{where}: expected an object")
        unknown = set(raw) - {"model_type", "reason", "owner"}
        if unknown:
            raise SourceClassBaselineError(
                f"{where}: unknown field(s) {sorted(unknown)}")
        name = raw.get("model_type")
        reason = raw.get("reason")
        if not isinstance(name, str) or not name:
            raise SourceClassBaselineError(
                f"{where}: model_type must be a non-empty string")
        if name in out:
            raise SourceClassBaselineError(
                f"{where}: duplicate model_type {name!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise SourceClassBaselineError(
                f"{where}: a baseline entry without a reason is silent debt")
        out[name] = reason.strip()
    return out


def check_source_class_declarations(manifests, root: Path) -> int:
    """The undeclared source_class set may not grow without a diff."""
    try:
        baseline = load_source_class_baseline(root)
    except SourceClassBaselineError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    known = {m.model_type for m in manifests}
    undeclared = {m.model_type for m in manifests
                  if not (m.source_class_type or m.source_class_arch)}
    new = sorted(undeclared - set(baseline))
    stale = sorted((set(baseline) & known) - undeclared)
    unknown = sorted(set(baseline) - known)
    for name in new:
        print(f"FAIL source_class undeclared: {name} (not in "
              f"tools/{SOURCE_CLASS_BASELINE_FILE})", file=sys.stderr)
    for name in stale:
        print(f"FAIL source_class baseline entry is stale: {name} now "
              f"declares its class; remove the entry", file=sys.stderr)
    for name in unknown:
        print(f"FAIL source_class baseline names unknown model_type: {name}",
              file=sys.stderr)
    print(f"source_class declarations: undeclared={len(undeclared)} "
          f"baseline={len(baseline)} new={len(new)} stale={len(stale)} "
          f"unknown={len(unknown)}")
    return 1 if new or stale or unknown else 0


def non_model_tests(root: Path):
    """Test files that belong to no model: infrastructure and guards.

    Frozen on purpose: a new infrastructure test is added here in the same
    commit, which keeps the orphan check (Review Focus #1) honest.
    """
    claimed = set()
    for path in sorted((root / "models").glob("*/*.json")):
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        overrides = doc.get("target_overrides", {})
        for names in doc.get("stages", {}).values():
            for target in names:
                claimed.add(target)
                for src in overrides.get(target, {}).get("sources", ()):
                    claimed.add(Path(src).stem)
    explicit = _NON_MODEL_TESTS
    return sorted(claimed | explicit)


_NON_MODEL_TESTS = frozenset({
    # Shared model-test drivers: one TU serving every model of a stage kind.
    # They are named by the manifests' `form`, not by a stage list.
    "test_parity_gate",
    "test_selfcheck_driver",
    # Nemotron-3.5-Decision-8B ingestion in flight (stages 1-7): the manifest
    # row lands with the Stage-8 gate work, which claims these targets.
    "test_nemotron_dense_convert",
    "test_nemotron_dense_loader",
    "test_nemotron_dense_kernels",
    "test_nemotron_dense_decision",
    "test_nemotron_dense_model",
    "test_absl_container_guard", "test_absl_format_guard", "test_anthropic_endpoint", "test_arrow_tree_integrity",
    "test_arrow_usage_guard", "test_arrow_validation",
    "test_index_codec_rule", "test_storage_select_profile", "test_explain_artifact",
    "test_governor_unified_memory", "test_cuda_toolkit_rules",
    "test_topk_backend", "test_batch_copy_rules", "test_router_topk_dispatch",
    "test_batch_copy",
    "test_cuda_toolkit_guard_nofp4",
    "test_arch_support_guard", "test_codec_profile_convert", "test_dense_bf16_load", "test_attnres_kernels", "test_blackwell_micro_gemm", "test_blackwell_perf_deepseek",
    "test_blackwell_perf_dense", "test_blackwell_perf_glm", "test_blackwell_perf_kimi", "test_blackwell_perf_moe",
    "test_blackwell_tc_mma", "test_code_naming_guard", "test_code_selfcheck", "test_converter_helpers", "test_tool_format_json", "test_config_json",
    "test_core", "test_ctest_labels_guard", "test_cuda_event_wait", "test_cuda_toolkit_guard",
    "test_det_selfcheck", "test_dec_selfcheck", "test_diagnostics", "test_expert_store", "test_expert_store_guard",
    "test_extractor_corpus", "test_gpu_test_lock", "test_mcp_selfcheck",
    "test_expert_store_stage", "test_fabric_client", "test_fabric_wire", "test_fast_load",
    "test_fast_math_guard_cross_tu", "test_fast_math_guard_other_tu", "test_fsi_selfcheck", "test_generation_cli",
    "test_generation_stream", "test_geometry_guard", "test_gpu_perf", "test_gpu_power",
    "test_hardware_profile", "test_http_server", "test_incremental_detokenizer", "test_infrastructure_guard",
    "test_integrated_pipeline", "test_json_escape", "test_kernels_common", "test_kv_cache_layout", "test_kv_cache_layout_device",
    "test_license_guard", "test_lifecycle_plan", "test_logging_guard", "test_lsx_gemv",
    "test_lsx_kernels", "test_lsx_nvfp4_dispatch", "test_manifest_sync", "test_model_engine",
    # TaskMosaic advisory pipeline: infrastructure (host-only library + one
    # demo), it owns no model and appears in no manifest stage list.
    "test_taskmosaic_guided_advisory_dag",
    # TaskMosaic quantum router: same host-only infrastructure boundary.
    "test_taskmosaic_quantum_router_dag",
    # Optional execution-provider adapter (SKIP when not configured).
    "test_lsxcudaq_backend",
    "test_model_factory", "test_model_independence_guard", "test_model_integrity", "test_model_runtime",
    "test_model_suite_guard", "test_mosaic_frontend_route", "test_mosaic_network", "test_nvfp4_pack",
    "test_unified_selfcheck",
    "test_tool_selfcheck",
    "test_tool_capture_selftest",
    "test_nvfp4_scale", "test_parity_selfcheck_naming_guard", "test_path_registry", "test_perf_baseline",
    "test_perf_baseline_logic", "test_perf_knobs_apply", "test_pread_pool", "test_cpu_thread_pool", "test_cpu_moe_hybrid_threads", "test_cpu_moe_gemv", "test_cpu_moe_expert", "test_cpu_moe_hybrid_split", "test_cpu_moe_hybrid_seam", "test_host_moe_parity",
    "test_cpu_moe_gigachat_adapter", "test_prompt_bridge",
    "test_resource_governor", "test_runtime_tuner", "test_safetensors", "test_sampling",
    "test_schema_views", "test_stream_read_ceiling", "test_stream_scratch", "test_tokenizer",
    "test_tokenizer_arrows", "test_tokenizer_vocab_contract", "test_tool_format", "test_vram_estimate",
    # Hardware-native codec contract + storage layer: infrastructure, not model
    # tests. They are registered in tests/CMakeLists.txt and apps/lsxforge/tests
    # and belong to no model's stage list.
    "test_hardware_target", "test_storage_roots", "test_storage_artifact",
    "test_storage_artifact_writer", "test_storage_verify", "test_load_codec_gate",
    "test_path_shape_guard", "test_model_report_guard", "test_model_identity", "test_forge_codec_profile",
    "test_index_layout", "test_index_fields",
    # The codec contract on the two bootstrap artifacts (plan Task 9a step 2):
    # one test serving two models, so it belongs to neither model's stage list.
    "test_bootstrap_artifacts",
    # Portability / build-hygiene guards found while bringing the tree up on
    # JetPack 6.2.1 (aarch64, CUDA 12.6): the model.index.json facade that keeps
    # simdjson out of the deepseek .cu loaders, the device-TU include closure
    # (no .cu may reach simdjson/spdlog), and the <cmath> spelling guard. All are
    # infrastructure — they own no model and appear in no stage list.
    "test_model_index_routing", "test_device_tu_includes_guard",
    "test_portable_math_guard",
    # The HardwareTarget-keyed execution dispatcher and its structural guard
    # (plan Task 17a): one table for every target, plus the scan that keeps raw
    # device-property checks out of device TUs. Neither owns a model.
    "test_exec_dispatch", "test_exec_dispatch_guard",
    # Per-profile golden resolution (plan Task 21), shared by all four gates.
    "test_golden_profile_resolution",
    # The per-channel INT8 weight quantizer (plan Task 17): the converter side of
    # the int8-w8a16 profile, shared by every dense family that ships it.
    "test_int8_quant",
    # The blocked (row-windowed) quantiser entry the converters call instead of
    # the one-shot one: 5.25 GiB of PLE table in a single cudaMalloc is ENOMEM on
    # a 16 GB unified-memory board. Host TU and model-neutral — it pins that
    # blocking changes no CODE and no SCALE, not any family's geometry.
    "test_int8_quant_blocked",
    # The W8A16 decode GEMV (plan Task 19) and prefill GEMM (Task 20): shared
    # kernel-layer parity tests, owned by no model.
    "test_lsx_gemv_int8",
    "test_gemm_w8a16",
})


# ── emitters ──────────────────────────────────────────────────────────────

def cstr(value):
    if value is None:
        return "nullptr"
    out = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{out}"'


def emit_header(manifests) -> str:
    models = sorted(manifests, key=lambda m: m.model_type)
    # One row per (model_type, profile) that has a MEASURED tree on disk. The
    # preflight needs it as the appeal a conservative size estimate gets: the
    # estimate is deliberately over-booked (one worst-case ratio per profile), so
    # a shortfall that this model's own artifact already disproved must not block
    # a conversion. Emitted only where `artifact.tree_bytes` is recorded, so an
    # unbuilt profile contributes nothing and the preflight reads 0 = "no
    # history" rather than inventing one.
    trees = []
    for m in models:
        for prof in sorted(m.profiles or {}):
            body = (m.profiles[prof] or {})
            tree = (body.get("artifact") or {}).get("tree_bytes")
            if not tree:
                continue
            trees.append('    {%s, %s, %dull},'
                         % (cstr(m.model_type), cstr(prof), int(tree)))
    rows = []
    for m in models:
        rows.append(
            "    {%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %d, %s, %s, %s, %d, %s, %s, %s, %s, %s},"
            % (cstr(m.model_type), cstr(m.family), cstr(m.variant),
               cstr(m.model_class), cstr(m.verification_class),
               cstr(m.model_header), cstr(m.passport),
               cstr(m.ns), cstr(m.format_tag), cstr(m.vault_org),
               cstr(m.vault_dir), cstr(m.vault_profile),
               cstr(m.vault_env), m.tokenizer_kind,
               "true" if m.auto_path_determinism else "false",
               "true" if m.cooperative_cancel else "false",
               "true" if m.selfcheck_frame_prompt else "false",
               m.selfcheck_max_gen,
               "true" if m.selfcheck_bit_exact else "false",
               "true" if m.convert_residual_plane else "false",
               cstr(m.source_class_type),
               cstr(m.source_class_arch),
               cstr(m.forge_flag)))
    targets = []
    for m in models:
        for t in sorted(m.targets(), key=lambda x: (x.stage, x.name)):
            targets.append(
                "    {%s, %s, %s, %s, %s, %d, %s, %s, %s},"
                % (cstr(t.model_type), cstr(t.stage), cstr(t.name),
                   cstr(t.source), cstr(t.label), t.timeout,
                   "true" if t.skip else "false",
                   cstr(";".join(t.env)) if t.env else "nullptr",
                   cstr(t.resource_lock)))
    lifecycle = []
    for m in models:
        for tu in m.lifecycle_tu:
            lifecycle.append("    {%s, %s}," % (cstr(m.model_type), cstr(tu)))

    debt = []
    for m in models:
        for stage in sorted(m.golden_debt):
            debt.append("    {%s, %s, %s}," % (
                cstr(m.model_type), cstr(stage), cstr(m.golden_debt[stage])))

    return f"""// generated by tools/gen_model_manifest.py from models/<org>/<model>.json -- do not edit
#pragma once
#include <cstddef>
namespace lsxmanifest {{
struct ModelRow {{
    const char *model_type; const char *family; const char *variant;
    const char *model_class;
    // Verification class (manifest `verification_class`): generative_llm,
    // decision_scorer, or one of the reserved future classes.
    const char *verification_class;
    const char *model_header; const char *passport;
    const char *ns; const char *format_tag;
    // The store's own spelling: the checkpoint is
    // <source root>/<vault_org>/<vault_dir> and the artifact is
    // <artifact root>/<vault_org>/<vault_dir>/<vault_profile>.
    const char *vault_org; const char *vault_dir; const char *vault_profile;
    const char *vault_env; int tokenizer_kind;
    bool auto_path_determinism; bool cooperative_cancel;
    bool selfcheck_frame_prompt; int selfcheck_max_gen;
    bool selfcheck_bit_exact;
    // Conversion-time choice for this model (see MODEL_FIELDS): the second NVFP4
    // plane (the residual) on every projection. TRUE only where the ~8-bit body
    // still fits the card the model is served on.
    bool convert_residual_plane;
    // The checkpoint class this row expects (config.json model_type /
    // architectures[0]); nullptr when the row does not declare it, in which case
    // the preflight reports "undeclared" rather than passing.
    const char *source_class_type; const char *source_class_arch;
    // The flag that gets this row to its artifact (`--qwen`, `--deepseek_v41`).
    // Emitted so a refusal can name the operator's OWN command instead of
    // pointing at a document, and so a guard can prove every row's flag selects
    // a converter (a declared-but-unwired flag is the --gigachat4-708b class).
    const char *forge_flag;
}};
// One MEASURED artifact tree: `artifact.tree_bytes` from the row's profile. The
// preflight compares the free space against the conservative estimate first and
// against this second: a shortfall the model's own history disproves is a
// warning, not a refusal.
struct ProfileTreeRow {{
    const char *model_type; const char *profile; unsigned long long tree_bytes;
}};
struct TargetRow {{
    const char *model_type; const char *stage; const char *target;
    const char *source; const char *label; int timeout; bool skip;
    const char *env; const char *resource_lock;
}};
struct LifecycleRow {{ const char *model_type; const char *tu; }};
struct DebtRow {{ const char *model_type; const char *stage; const char *reason; }};
inline constexpr ModelRow kModels[] = {{
{chr(10).join(rows)}
}};
inline constexpr TargetRow kTargets[] = {{
{chr(10).join(targets)}
}};
inline constexpr LifecycleRow kLifecycle[] = {{
{chr(10).join(lifecycle)}
}};
inline constexpr DebtRow kDebt[] = {{
{chr(10).join(debt)}
}};
inline constexpr ProfileTreeRow kProfileTrees[] = {{
{chr(10).join(trees)}
}};
inline constexpr std::size_t kModelCount = {len(models)};
inline constexpr std::size_t kLifecycleCount = {len(lifecycle)};
inline constexpr std::size_t kDebtCount = {len(debt)};
inline constexpr std::size_t kTargetCount = {len(targets)};
inline constexpr std::size_t kProfileTreeCount = {len(trees)};
}}  // namespace lsxmanifest
"""


def _env_list(env):
    return ";".join(env)


def sanitise_label(model_type: str) -> str:
    """A ctest label that is safe under -L (a regex).

    `.` is the only metacharacter in the 50 ids today, but the rule is general:
    anything outside [A-Za-z0-9_-] becomes `_`. Docs must still ANCHOR the
    filter, because six ids are a prefix of another model's id (`kimi-k3` /
    `kimi-k3.1-pro`), so an unanchored -L selects the sibling too.
    """
    return "model-" + re.sub(r"[^A-Za-z0-9_-]", "_", model_type)


def emit_cmake(manifests) -> str:
    """Registration only: add_test + set_tests_properties, never add_executable.

    Build wiring (add_executable, the CUDA OBJECT libraries, per-target include
    dirs and defines) stays in tests/CMakeLists.txt: it is per-target compile
    reality, not a projection of the model registry. What IS derived here is the
    part that drifted silently - labels, timeouts, skip codes, resource locks and
    environments - which is exactly what the ctest oracle records.

    A target claimed by several models (test_deepseek_tool_framing is named by all
    three deepseek rows) is registered ONCE; re-registering a name would make one
    manifest's label and timeout silently win over another's.
    """
    # target name -> every row that claims it. 34 targets are shared
    # (test_deepseek_tool_framing belongs to all four deepseek rows), and a
    # renamed target cannot carry two names while a label list can. The map is
    # built BEFORE the emit loop because that loop skips every later claimer.
    claimers: dict[str, set[str]] = {}
    for m in manifests:
        for t in m.targets():
            claimers.setdefault(t.name, set()).add(m.model_type)

    emitted = set()
    out = ["# generated by tools/gen_model_manifest.py from models/<org>/<model>.json -- do not edit", ""]
    for m in sorted(manifests, key=lambda x: x.model_type):
        out.append(f"# ---- {m.model_type}" + (f" ({m.notes})" if m.notes else ""))
        for t in sorted(m.targets(), key=lambda x: (STAGES.index(x.stage), x.name)):
            if t.name in emitted:
                continue
            emitted.add(t.name)
            # The category FIRST, then one label per claiming row. Quoted: CMake
            # would otherwise split the `;`-list into separate arguments, and the
            # guard reads the quoted form.
            labels = ";".join([t.label] + sorted(
                sanitise_label(mt) for mt in claimers[t.name]))
            if t.stage == "perf":
                out.append(f"add_test(NAME {t.name} COMMAND {PERF_BINARY} "
                           f"\"{t.perf_case}\")")
                props = [f'LABELS "{labels}"']
                if t.timeout:
                    props.append(f"TIMEOUT {t.timeout}")
                if t.skip:
                    props.append("SKIP_RETURN_CODE 4")
                if t.resource_lock:
                    props.append(f'RESOURCE_LOCK "{t.resource_lock}"')
                out.append(f"set_tests_properties({t.name} PROPERTIES "
                           + " ".join(props) + ")")
                if t.env:
                    out.append(f"set_tests_properties({t.name} PROPERTIES "
                               f'ENVIRONMENT "{_env_list(t.env)}")')
                out.append("")
                continue

            if t.command != t.name or t.filter:
                props = [f'LABELS "{labels}"']
                if t.timeout:
                    props.append(f"TIMEOUT {t.timeout}")
                if t.skip:
                    props.append("SKIP_RETURN_CODE 4")
                if t.resource_lock:
                    props.append(f'RESOURCE_LOCK "{t.resource_lock}"')
                quoted = f' "{t.filter}"' if t.filter else ""
                out.append(f"add_test(NAME {t.name} COMMAND {t.command}{quoted})")
                out.append(f"set_tests_properties({t.name} PROPERTIES "
                           + " ".join(props) + ")")
                if t.env:
                    out.append(f"set_tests_properties({t.name} PROPERTIES "
                               f'ENVIRONMENT "{_env_list(t.env)}")')
                out.append("")
                continue

            if t.form == "selfcheck":
                out.append(f"add_test(NAME {t.name} COMMAND {t.command or t.name})")
                props = []
                if t.timeout:
                    props.append(f"TIMEOUT {t.timeout}")
                if t.skip:
                    props.append("SKIP_RETURN_CODE 4")
                if t.resource_lock:
                    props.append(f'RESOURCE_LOCK "{t.resource_lock}"')
                if props:
                    out.append(f"set_tests_properties({t.name} PROPERTIES "
                               + " ".join(props) + ")")
                out.append(f"set_tests_properties({t.name} PROPERTIES "
                           f'LABELS "{labels}")')
                # The placement pin and the expected hash. A recorded hash that no
                # target passes to the runtime is a declaration nothing consults,
                # which is the class of rot this generator exists to prevent.
                if t.env:
                    out.append(f"set_tests_properties({t.name} PROPERTIES "
                               f'ENVIRONMENT "{_env_list(t.env)}")')
                out.append("")
                continue

            if t.form == "parity":
                # One driver, one binary per (model, kind): the model and the
                # gate kind are compile-time constants, everything else comes
                # from the manifest row.
                out.append(
                    f"add_test(NAME {t.name} COMMAND {t.name})")
                props = []
                if t.timeout:
                    props.append(f"TIMEOUT {t.timeout}")
                if t.skip:
                    props.append("SKIP_RETURN_CODE 4")
                if t.resource_lock:
                    props.append(f'RESOURCE_LOCK "{t.resource_lock}"')
                if props:
                    out.append(f"set_tests_properties({t.name} PROPERTIES "
                               + " ".join(props) + ")")
                out.append(f"set_tests_properties({t.name} PROPERTIES "
                           f'LABELS "{labels}")')
                if t.env:
                    out.append(f"set_tests_properties({t.name} PROPERTIES "
                               f'ENVIRONMENT "{_env_list(t.env)}")')
                out.append("")
                continue

            if t.form == "helper":
                # A target that builds its own executable through the helper
                # (its build wiring is one statement, not a block).
                all_sources = [t.source, *t.sources]
                args = [f"NAME {t.name}", "SOURCES " + " ".join(all_sources),
                        "LINK lsxcommon",
                        f'INCLUDE "${{PROJECT_SOURCE_DIR}}/libs/lsxcommon/src"']
                if t.defines:
                    args.append("DEFINE " + " ".join(
                        '"' + d.replace('"', '\\"') + '"' for d in t.defines))
                # The helper's LABEL argument is a ONE-VALUE keyword, and
                # cmake_parse_arguments splits on `;` before one-value parsing,
                # so a label LIST passed there is truncated to the category and
                # the model labels are dropped (measured on this tree's helper).
                # Its own contract says to omit it in that case; the quoted
                # property call below merges with what the helper wrote, so
                # SKIP/TIMEOUT/ENV/RESOURCE_LOCK all survive.
                if t.timeout:
                    args.append(f"TIMEOUT {t.timeout}")
                if t.skip:
                    args.append("SKIP")
                if t.env:
                    args.append(f'ENV "{_env_list(t.env)}"')
                emit = "lsx_add_cuda_test" if t.cuda else "lsx_add_test"
                out.append(emit + "(" + " ".join(args) + ")")
                out.append(f"set_tests_properties({t.name} PROPERTIES "
                           f'LABELS "{labels}")')
                if t.resource_lock:
                    out.append(f'set_tests_properties({t.name} PROPERTIES '
                               f'RESOURCE_LOCK "{t.resource_lock}")')
                out.append("")
                continue

            # Registration only; the build wiring stays in tests/CMakeLists.txt.
            out.append(f"add_test(NAME {t.name} COMMAND {t.name})")
            props = []
            if t.timeout:
                props.append(f"TIMEOUT {t.timeout}")
            if t.skip:
                props.append("SKIP_RETURN_CODE 4")
            if t.resource_lock:
                props.append(f'RESOURCE_LOCK "{t.resource_lock}"')
            if props:
                out.append(f"set_tests_properties({t.name} PROPERTIES "
                           + " ".join(props) + ")")
            if t.env:
                out.append(f"set_tests_properties({t.name} PROPERTIES "
                           f'ENVIRONMENT "{_env_list(t.env)}")')
            out.append(f"set_tests_properties({t.name} PROPERTIES "
                       f'LABELS "{labels}")')
            out.append("")
    return "\n".join(out)


def emit_registry(manifests) -> str:
    """A complete TU fragment: includes at file scope, one registration function.

    It must be included from FILE scope, not inside a function: the per-model
    headers cannot be expanded inside a lambda body.
    """
    models = sorted(manifests, key=lambda m: m.model_type)
    lines = ["// generated by tools/gen_model_manifest.py -- do not edit",
             "// Included at file scope by libs/lsxcommon/src/model_registry.cpp.",
             ""]
    # One include per HEADER, not per model: siblings can share a model header
    # (granite-switch 30B and 8B are two classes in one TU), and a duplicate
    # `#include` line reads like a copy-paste bug in a file nobody may edit by
    # hand. `pragma once` makes it harmless; the line is removed for clarity.
    seen_headers = set()
    for m in models:
        if m.model_header in seen_headers:
            continue
        seen_headers.add(m.model_header)
        lines.append(f'#include "{m.model_header}"')
    lines += ["", "namespace lsxcommon {", "namespace {", "",
              "void RegisterAllModels()", "{"]
    for m in models:
        lines.append(f"    LsxModelFactory::Register<{m.model_class}>();")
    if any(m.aliases for m in models):
        lines += ["",
                  "    // Vault-normalized aliases: path auto-detection lower-cases the",
                  "    // directory name, so a tree stored as \"Beam-1.0-501B-A23B\" must",
                  "    // also resolve as \"beam-1.0-501b-a23b\". Declared per manifest row",
                  "    // (validation: an alias is exactly the lower-cased vault dir)."]
        for m in models:
            for alias in m.aliases:
                lines.append(
                    f'    LsxModelFactory::Register("{alias}", [](const '
                    f"ModelInitConfig &c) {{ return "
                    f"std::make_unique<{m.model_class}>(c); }});")
    lines += ["}", "", "}  // namespace", "}  // namespace lsxcommon", ""]
    return "\n".join(lines)


def emit_model_section(m, baseline) -> str:
    """The catalogue block for one model. Kept separate so the line budget is
    measured on the same text that gets written (see check_doc_budget)."""
    gates = []
    for stage in ("selfcheck", "fsi", "code", "det", "mcp", "tool", "dec"):
        names = m.stages.get(stage, [])
        if stage == "tool" and not names and stage not in m.golden_debt:
            continue
        gates.append(
            f"{stage}: "
            f"{'debt' if stage in m.golden_debt else ('yes' if names else 'no')}")
    perf = (baseline or {}).get(m.model_type, {})
    perf_row = (f"{perf.get('tokens_per_sec')} t/s ({perf.get('mode')}, "
                f"{perf.get('date')})" if perf else "not seeded")
    out = [
        f"## {m.model_type}",
        "",
        f"- family `{m.family}`" + (f", variant `{m.variant}`" if m.variant else ""),
        # The passport IS the geometry source (constexpr under static_assert),
        # so the line says so rather than leaving a reader to wonder whether the
        # numbers were omitted by accident.
        f"- class `{m.model_class}`/`{m.verification_class}`, "
        f"namespace `{m.ns}`",
        f"- geometry: `{m.passport}` (frozen constants, static_assert-checked)",
    ]
    if m.format_tag or m.forge_flag:
        out.append(
            (f"- format `{m.format_tag}`" if m.format_tag else "- format not "
             f"declared")
            + (f", forge `{m.forge_flag}`" if m.forge_flag else ""))
    if m.tokenizer_kind:
        out.append(f"- tokenizer kind {m.tokenizer_kind}")
    # The store is org-nested and split, so a row has to name its qualified
    # location and its codec profile. A line that named only `vault_dir` pointed
    # at `<root>/phi-4`, a path no `ls` shows: the catalogue described a layout
    # the store had stopped using. The ROOTS are identical for every row and are
    # stated once in the legend below the title.
    # One line, because the catalogue has a per-model character budget and the
    # profile facts belong next to the location they describe anyway.
    out.append(f"- store `{m.vault_org}/{m.vault_dir}` (env `{m.vault_env}`); "
               + "; ".join(profile_line(name, body, m.vault_profile)
                           for name, body in m.profiles.items()))
    out.append(f"- lifecycle TUs: "
               f"{', '.join(f'`{t}`' for t in m.lifecycle_tu) or 'none declared'}")
    out.append(f"- gates: {'; '.join(gates)}")
    out.append(f"- perf: {perf_row}")
    if m.golden_debt:
        out.append("- debt: " + "; ".join(
            f"{k} — {v}" for k, v in sorted(m.golden_debt.items())))
    # Absence is stated, not silent: the report is Model Ingestion Protocol
    # stage 9, and a catalogue that simply omits the line lets a missing one read
    # as "not applicable".
    out.append(f"- report: `{m.report}`" if m.report
               else "- report: **not written** (stage-9 debt)")
    if m.notes:
        out.append(f"- notes: {m.notes}")
    return "\n".join(out) + "\n"


def profile_line(name, body, preferred):
    """One catalogue phrase per codec profile: what it holds and how it scored.

    A `not-built` profile says so in one word; a built one names its codecs, the
    hardware target, the artifact digest prefix and the gate tally, because those
    are the four facts that make a verdict auditable.
    """
    tag = f"`{name}`" + (" (preferred)" if name == preferred else "")
    if body.get("status") != "built":
        return f"{tag} — not built"
    art = body.get("artifact", {})
    gates = body.get("gates") or {}
    tally = ", ".join(
        f"{g} {'pass' if gates[g]['result'] == 'pass' else gates[g]['result']}"
        for g in ("selfcheck", "fsi", "code", "det", "mcp", "tool", "dec") if g in gates)
    return (f"{tag} — built for `{body['target']}`, codecs "
            f"{'|'.join(body['codecs'])}, sha256 `{art.get('sha256', '')[:12]}…`"
            + (f", {tally}" if tally else ""))


def emit_docs(manifests, baseline) -> str:
    lines = [
        "# Models — generated catalogue",
        "",
        "<!-- generated by tools/gen_model_manifest.py from models/<org>/<model>.json;",
        "     do not edit. `ctest -R test_manifest_sync` fails on any drift. -->",
        "",
        f"{len(manifests)} registered models. Per-model narrative, rationale and",
        "history live in `docs/model-reports/`; gate verdicts in",
        "`docs/SELFCHECK_MATRIX.md`; throughput in `tests/perf/perf_baselines.json`.",
        "",
        "Layout: the source store is org-nested — a checkpoint is "
        "`<source root>/<org>/<model>` (`LSX_SOURCE_ROOT`, which has NO "
        "default) — and the artifact store MIRRORS it: "
        "`<artifact root>/<org>/<model>/<profile>` (`LSX_ARTIFACT_ROOT`, also no "
        "default). Each row below gives `<org>/<model>` and the profile; the roots "
        "are not repeated.",
        "",
        "Legend: `gates: <stage>: yes` means the stage target and its golden exist — not that every probe passed (measured verdicts, including documented red cells, are in `docs/SELFCHECK_MATRIX.md`); `debt` means the golden was never captured.",
        "",
    ]
    for m in sorted(manifests, key=lambda x: (x.family, x.model_type)):
        lines.append(emit_model_section(m, baseline).rstrip("\n"))
        lines.append("")
    return "\n".join(lines) + "\n"


def check_matrix(manifests, root):
    """The matrix holds measured verdicts, so it is not generated.

    What IS checked: every model row in the matrix exists in the manifests, and
    every `debt` cell corresponds to a declared `golden_debt` reason. That is the
    drift direction that matters - a manifest row renamed or a debt resolved
    without the matrix following it.
    """
    path = root / "docs" / "SELFCHECK_MATRIX.md"
    if not path.is_file():
        return []
    text = path.read_text()
    # Only the model verdict tables: they are the ones with this header. Other
    # tables in the file describe what a gate MEANS, not a model.
    tail = text.split("| model (passport) |", 1)
    if len(tail) < 2:
        return []
    rows = []
    for block in re.split(r"\n## ", tail[1]):
        for line in block.splitlines():
            m = re.match(r"^\|\s*\**([a-z0-9][a-z0-9.\-]*)\**\s*\|", line)
            if m and m.group(1) != "model":
                rows.append(m.group(1))
    known = {m.model_type for m in manifests}
    return [f"docs/SELFCHECK_MATRIX.md: row {name!r} has no manifest row"
            for name in rows
            if name not in known and name not in ("model (passport)",)]


SELFCHECK_MATRIX_BEGIN = "<!-- BEGIN GENERATED verification-summary -->"
SELFCHECK_MATRIX_END = "<!-- END GENERATED verification-summary -->"


def _profile_gate_result(m, gate):
    """The measured result for `gate`, preferred profile first."""
    pref = (m.profiles or {}).get(m.vault_profile) or {}
    g = (pref.get("gates") or {}).get(gate)
    if isinstance(g, dict):
        return g.get("result", "")
    for name in sorted(m.profiles or {}):
        body = m.profiles[name] or {}
        g = (body.get("gates") or {}).get(gate)
        if isinstance(g, dict):
            return g.get("result", "")
    return ""


def _gate_cell(m, gate):
    if gate in m.stages and m.stages.get(gate):
        if gate in m.golden_debt:
            return "debt"
        return _profile_gate_result(m, gate) or "declared"
    if gate in m.golden_debt:
        return "debt"
    return "—"


def render_selfcheck_summary(manifests):
    """The generated verification-class column + one-row-per-model summary."""
    ordered = sorted(manifests, key=lambda m: m.model_type)
    counts = {c: 0 for c in VERIFICATION_CLASSES}
    for m in ordered:
        counts[m.verification_class] = counts.get(m.verification_class, 0) + 1
    gates = ("selfcheck", "fsi", "code", "det", "mcp", "tool", "dec")
    lines = [
        "## Verification classes — generated summary",
        "",
        "<!-- generated by tools/gen_model_manifest.py from models/<org>/<model>.json;",
        "     do not edit. `--check --strict` fails on drift; regenerate with",
        "     `python3 tools/gen_model_manifest.py --matrix docs/SELFCHECK_MATRIX.md --root .`. -->",
        "",
        f"{len(ordered)} models: " + ", ".join(
            f"{counts.get(c, 0)} {c}" for c in VERIFICATION_CLASSES
            if counts.get(c, 0)) + ".",
        "",
        "| verification_class | required gates | models |",
        "|---|---|---|",
    ]
    for c in VERIFICATION_CLASSES:
        if not counts.get(c, 0):
            continue
        req = VERIFICATION_REQUIRED_STAGES.get(c, ())
        lines.append(f"| {c} | {', '.join(req) if req else '—'} | {counts[c]} |")
    lines += [
        "",
        "| model | verification_class | SelfCheck | FSI | CODE | DET | MCP | TOOL | DEC | preferred profile gates |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in ordered:
        cells = [m.model_type, m.verification_class] + [
            _gate_cell(m, g) for g in gates]
        prof = (m.profiles or {}).get(m.vault_profile) or {}
        pg = prof.get("gates") or {}
        pg_text = ", ".join(
            f"{g}={pg[g].get('result', '')}" for g in gates if g in pg) or "—"
        lines.append("| " + " | ".join(cells + [pg_text]) + " |")
    return "\n".join(lines) + "\n"


def render_selfcheck_matrix(existing, manifests):
    """Replace (or insert) the generated verification-summary block.""" 
    block = (SELFCHECK_MATRIX_BEGIN + "\n" +
             render_selfcheck_summary(manifests) + SELFCHECK_MATRIX_END + "\n")
    if SELFCHECK_MATRIX_BEGIN in existing and SELFCHECK_MATRIX_END in existing:
        before, rest = existing.split(SELFCHECK_MATRIX_BEGIN, 1)
        _, after = rest.split(SELFCHECK_MATRIX_END, 1)
        return before + block + after
    marker = "## What the five gates mean"
    if marker in existing:
        head, tail = existing.split(marker, 1)
        return head + block + "\n" + marker + tail
    if existing and not existing.endswith("\n"):
        existing += "\n"
    return existing + ("\n" if existing else "") + block


def check_selfcheck_matrix(root, manifests):
    """The committed matrix must carry the current generated summary block."""
    path = root / "docs" / "SELFCHECK_MATRIX.md"
    if not path.is_file():
        return ["docs/SELFCHECK_MATRIX.md: file missing"]
    text = path.read_text()
    if SELFCHECK_MATRIX_BEGIN not in text or SELFCHECK_MATRIX_END not in text:
        return [
            "docs/SELFCHECK_MATRIX.md: generated verification summary block "
            "missing - regenerate with --matrix docs/SELFCHECK_MATRIX.md"]
    want = (SELFCHECK_MATRIX_BEGIN + "\n" +
            render_selfcheck_summary(manifests) + SELFCHECK_MATRIX_END)
    start = text.index(SELFCHECK_MATRIX_BEGIN)
    end = text.index(SELFCHECK_MATRIX_END, start) + len(SELFCHECK_MATRIX_END)
    if text[start:end] != want:
        return [
            "docs/SELFCHECK_MATRIX.md: generated verification summary is "
            "stale - regenerate with --matrix docs/SELFCHECK_MATRIX.md"]
    return []


def load_manifests(root: Path, partial=False):
    mdir = root / "models"
    # models/<org>/<model>.json — one file per model, nested by the store's own
    # org segment. A flat file at models/ root is refused by rule 0 rather than
    # silently ignored, which is why the glob is */*.json and not **/*.json.
    paths = sorted(mdir.glob("*/*.json")) if mdir.is_dir() else []
    manifests = [load_one(p) for p in paths]
    return manifests


def perf_baseline(root: Path):
    path = root / "tests" / "perf" / "perf_baselines.json"
    if not path.is_file():
        return {}
    entries = json.loads(path.read_text()).get("entries", [])
    latest = {}
    for e in entries:
        key = e.get("model_type", "")
        if not key or key.startswith("__"):
            continue
        if key not in latest or e.get("date", "") >= latest[key].get("date", ""):
            latest[key] = e
    return latest


def write(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    print(f"wrote {p} ({len(text.splitlines())} lines)", file=sys.stderr)


def project_targets(manifests):
    """The shape the ctest oracle records, for --diff-cmake."""
    out = {}
    for m in manifests:
        for t in m.targets():
            out[t.name] = {
                "name": t.name,
                "labels": [t.label],
                "timeout": t.timeout or None,
                "skip_return_code": 4 if t.skip else None,
                "environment": list(t.env),
                "resource_lock": t.resource_lock or None,
            }
    return out


def diff_cmake(manifests, baseline_path):
    doc = json.loads(Path(baseline_path).read_text())
    base = {t["name"]: t for t in doc["tests"]}
    mine = project_targets(manifests)
    norm = lambda t: json.dumps({"labels": sorted(t["labels"]),
                                 "timeout": t["timeout"],
                                 "skip_return_code": t["skip_return_code"],
                                 "environment": sorted(t["environment"]),
                                 "resource_lock": t["resource_lock"]},
                                sort_keys=True)
    problems, compared = [], 0
    for name, want in sorted(base.items()):
        got = mine.get(name)
        if got is None:
            continue          # not a model target (or not authored yet)
        compared += 1
        if norm(want) != norm(got):
            problems.append(f"{name}: baseline {norm(want)} != manifest {norm(got)}")
    missing = sorted(set(mine) - set(base))
    for name in missing:
        problems.append(f"{name}: manifest target absent from the baseline")
    print(f"compared {compared} targets, {len(problems)} difference(s)",
          file=sys.stderr)
    for p in problems:
        print(p)
    return 0 if not problems else 1


def self_test(root: Path):
    """Every schema rule is reported, proven against a LIVE manifest.

    The base is a real `models/<org>/<model>.json` row, mutated in memory. A checked-in copy
    of one was the obvious first design and it went stale the first time the tree
    moved (the deleted per-family gate files made the "valid" fixture invalid). A
    mutation of the real base cannot drift: if the base changes shape, this fails
    loudly.
    """
    # The registry is nested by org (models/<org>/<model>.json), so the
    # self-test's base row is addressed the same way — a self-test that could
    # not find a real row would silently stop proving anything.
    base_path = root / "models" / "RecursiveSI" / "flint.json"
    if not base_path.is_file():
        print(f"error: {base_path} is missing (self-test needs a real base row)",
              file=sys.stderr)
        return 2
    base = json.loads(base_path.read_text())

    cases = []

    def add(name, mutate, needle, cross_model=False, base="flint"):
        # Which row the case mutates. Most rules are about the row's SHAPE and
        # `flint` proves them; a rule about a BUILT profile needs a row that has
        # one, and mutating a `not-built` row could not express it at all
        # (there is no artifact to strip).
        cases.append((name, mutate, needle, cross_model, base))

    def unknown_stage(d):
        d["stages"]["mystery"] = ["test_x"]

    add("unknown_stage", unknown_stage, "unknown stage")

    def missing_passport(d):
        d["passport"] = "libs/lsxcommon/src/nope.h"

    add("missing_passport", missing_passport, "passport not found")

    def ktype_mismatch(d):
        d["model_class"] = "NotAFlintModel"

    add("ktype_mismatch", ktype_mismatch, "model_class not found in src")

    # ── verification_class: required field, class enum, gate agreement ───
    def missing_verification_class(d):
        d.pop("verification_class", None)

    add("missing_verification_class", missing_verification_class,
        "required field missing")

    def unknown_verification_class(d):
        d["verification_class"] = "not_a_class"

    add("unknown_verification_class", unknown_verification_class,
        "unknown verification_class")

    def generative_missing_gate(d):
        d["stages"]["fsi"] = []
        d.get("golden_debt", {}).pop("fsi", None)

    add("generative_missing_gate", generative_missing_gate,
        "requires gate stage 'fsi'")

    def generative_declares_dec(d):
        d["stages"]["dec"] = ["test_flint_moe_det_selfcheck"]

    add("generative_declares_dec", generative_declares_dec,
        "not valid for verification_class generative_llm")

    def decision_missing_dec(d):
        d["stages"].pop("dec", None)

    add("decision_missing_dec", decision_missing_dec,
        "requires gate stage 'dec'", base="decision")

    def decision_declares_generative(d):
        d["stages"]["selfcheck"] = ["test_nemotron_dense_dec_selfcheck"]

    add("decision_declares_generative", decision_declares_generative,
        "not valid for verification_class decision_scorer", base="decision")

    def generative_dec_profile_gate(d):
        d["profiles"]["nvfp4"]["gates"]["dec"] = {
            "result": "pass", "date": "2026-12-17"}

    add("generative_dec_profile_gate", generative_dec_profile_gate,
        "not declared by verification_class generative_llm", base="phi4")

    def verification_class_passport_mismatch(d):
        d["verification_class"] = "decision_scorer"

    add("verification_class_passport_mismatch",
        verification_class_passport_mismatch,
        "declares a kVerificationKind that differs", base="flint")

    def orphan_target(d):
        d["stages"]["model"].append("test_does_not_exist")

    add("orphan_target", orphan_target, "no source for target")

    def undeclared_gap(d):
        d["stages"]["model"] = []

    add("undeclared_gap", undeclared_gap, "gap without debt")

    def vault_env(d):
        d["vault"]["env"] = "LSX_TEST_WRONG_ROOT"

    add("vault_env", vault_env, "vault.env must be LSX_TEST_FLINT_ROOT")

    def duplicate_vault(d):
        d["vault"]["dir"] = "GLM-5.2"

    # Cross-model rules only run with more than one manifest in play.
    add("duplicate_vault", duplicate_vault, "already used by", cross_model=True)

    def namespace_clash(d):
        d["namespace"] = "lsxcommon::glm"

    add("namespace_clash", namespace_clash, "already owned by", cross_model=True)

    # The selfcheck probe fields decide the recorded logits_hash, so a typo in one
    # is a silent re-baseline. Only the integer needs range-checking; the three
    # booleans are coerced by load_one and cannot be out of range.
    def misspelled_field(d):
        d["selfcheck_frame_promt"] = True       # one letter short

    add("misspelled_field", misspelled_field, "unknown field")

    def probe_budget_zero(d):
        d["selfcheck_max_gen"] = 0

    add("probe_budget_zero", probe_budget_zero, "outside 2..4096")

    def probe_budget_huge(d):
        d["selfcheck_max_gen"] = 100000

    add("probe_budget_huge", probe_budget_huge, "outside 2..4096")

    # A parity gate's declared kind must agree with its target name and with the
    # stage that claims it. Both rules exist because `kind` was declared 143
    # times and read by nothing, so a row could claim MCP coverage while running
    # the DET gate and every guard would stay green.
    # The org is what makes a row resolvable in an org-nested store: without it
    # `<root>/<model>` names a directory no `ls` shows, and every gate resolves
    # a path that has never existed.
    def vault_org_missing(d):
        d["vault"].pop("org", None)

    add("vault_org_missing", vault_org_missing, "vault.org")

    def vault_org_empty(d):
        d["vault"]["org"] = ""

    add("vault_org_empty", vault_org_empty, "vault.org must be")

    # ── registry layout + per-profile schema ─────────────────────────────
    # The registry names WHERE a model lives and WHAT each codec profile of it
    # contains. A row that disagrees with its own path describes a location no
    # `ls` shows; a profile that reports gate metrics without an artifact hash
    # reports evidence for a tree that does not exist.
    def assign(name, value):
        def mut(d):
            d["profiles"]["nvfp4"]["artifact"][name] = value
        return mut

    def no_profiles(d):
        d["profiles"] = {}

    add("profiles_empty", no_profiles, "profiles")

    def preferred_missing(d):
        d["preferred_profile"] = "bf16"

    add("preferred_profile_missing", preferred_missing,
        "preferred_profile")

    def built_without_hash(d):
        d["profiles"]["nvfp4"]["artifact"].pop("sha256", None)

    add("built_without_hash", built_without_hash, "sha256", base="phi4")

    def built_short_hash(d):
        d["profiles"]["nvfp4"]["artifact"]["sha256"] = "deadbeef"

    add("built_short_hash", built_short_hash, "64 lower-case hex",
        base="phi4")

    def built_bad_codec(d):
        d["profiles"]["nvfp4"]["codecs"] = ["bf16", "fp7"]

    add("built_bad_codec", built_bad_codec, "unknown codec", base="phi4")

    # ── the logits hash: recorded evidence, not a note ──────────────────
    # `built_without_hash` above is about `artifact.sha256` (does the bytes
    # digest exist). These are about the SELFCHECK hash, which is a different
    # thing wearing a similar name: the first makes an artifact auditable, the
    # second makes a VERDICT reproducible.
    def selfcheck_hash_missing(d):
        d["profiles"]["nvfp4"]["gates"]["selfcheck"].pop("logits_hash", None)

    add("selfcheck_hash_missing", selfcheck_hash_missing,
        "built profile without a logits_hash", base="phi4")

    def selfcheck_hash_malformed(d):
        d["profiles"]["nvfp4"]["gates"]["selfcheck"]["logits_hash"] = "DEADBEEF"

    add("selfcheck_hash_malformed", selfcheck_hash_malformed,
        "16 lower-case hex", base="phi4")

    def selfcheck_hash_no_date(d):
        # The new rule must not become the first that lets a dateless
        # measurement through: the existing date rule fires first.
        g = d["profiles"]["nvfp4"]["gates"]["selfcheck"]
        g["logits_hash"] = "0123456789abcdef"
        g.pop("date", None)

    add("selfcheck_hash_no_date", selfcheck_hash_no_date,
        "records the date it was taken", base="phi4")

    def hybrid_hash_without_seam(d):
        # A hybrid hash on a model that never wires the hybrid seam declares
        # evidence no target can reproduce.
        g = d["profiles"]["nvfp4"]["gates"]["selfcheck"]
        g["logits_hash"] = "0123456789abcdef"
        g["logits_hash_hybrid"] = "fedcba9876543210"

    add("hybrid_hash_without_seam", hybrid_hash_without_seam,
        "_selfcheck_hybrid target", base="phi4")

    def built_no_target(d):        d["profiles"]["nvfp4"].pop("target", None)

    add("built_no_target", built_no_target, "hardware target", base="phi4")

    def gate_without_date(d):
        d["profiles"]["nvfp4"]["gates"]["fsi"].pop("date", None)

    add("gate_without_date", gate_without_date, "records the date",
        base="phi4")

    def gate_bad_result(d):
        d["profiles"]["nvfp4"]["gates"]["fsi"]["result"] = "green"

    add("gate_bad_result", gate_bad_result, "result must be one of",
        base="phi4")

    def unbuilt_with_gates(d):
        d["profiles"]["nvfp4"] = {"status": "not-built",
                                  "gates": {"fsi": {"result": "pass"}}}

    add("unbuilt_with_gates", unbuilt_with_gates,
        "cannot carry")

    def unknown_gate(d):
        d["profiles"]["nvfp4"]["gates"]["parity"] = {"result": "pass"}

    add("unknown_gate", unknown_gate, "unknown gate", base="phi4")

    def kind_mismatch(d):
        d["target_overrides"]["test_flint_moe_det_selfcheck"]["kind"] = "mcp"

    add("parity_kind_mismatch", kind_mismatch, "disagrees with the target name")

    def kind_not_a_gate(d):
        d["target_overrides"]["test_flint_moe_det_selfcheck"]["kind"] = "parity"

    add("parity_kind_not_a_gate", kind_not_a_gate,
        "disagrees with the target name")

    def stage_mismatch(d):
        d["stages"]["mcp"] = ["test_flint_moe_det_selfcheck"]

    add("parity_stage_mismatch", stage_mismatch,
        "is a 'det' gate but is claimed by the 'mcp' stage")

    def perf_subdir_returned(d):
        d["perf"]["vault_subdir"] = d["vault"]["dir"]

    add("perf_vault_subdir_is_a_second_spelling", perf_subdir_returned,
        "this second spelling built a path without the org")

    # The unmutated base must validate: that is the control, and it is what keeps
    # this mode honest (a validator that rejected everything would still report
    # "8/8").
    errs, _warn = validate([load_one(base_path)], root, partial=True)
    if errs:
        print("error: the base manifest does not validate:", file=sys.stderr)
        for e in errs:
            print("  " + e, file=sys.stderr)
        return 1

    # A row with a BUILT profile, for the artifact/measurement rules.
    phi4_path = root / "models" / "microsoft" / "phi-4.json"
    if not phi4_path.is_file():
        print("error: self-test needs models/microsoft/phi-4.json (a BUILT "
              "profile) to prove the artifact rules", file=sys.stderr)
        return 2
    decision_path = root / "models" / "nvidia" / \
        "NVIDIA-Nemotron-3.5-Decision-8B-BF16.json"
    if not decision_path.is_file():
        print("error: self-test needs the decision manifest to prove the "
              "decision_scorer rules", file=sys.stderr)
        return 2
    decision_base = json.loads(decision_path.read_text())
    bases = {"flint": base, "phi4": json.loads(phi4_path.read_text()),
             "decision": decision_base}
    errs, _warn = validate([load_one(phi4_path)], root, partial=True)
    if errs:
        print("error: the built-profile base does not validate:",
              file=sys.stderr)
        for e in errs:
            print("  " + e, file=sys.stderr)
        return 1
    errs, _warn = validate([load_one(decision_path)], root, partial=True)
    if errs:
        print("error: the decision base does not validate:",
              file=sys.stderr)
        for e in errs:
            print("  " + e, file=sys.stderr)
        return 1

    peer_path = root / "models" / "zai-org" / "GLM-5.2.json"
    peer = load_one(peer_path) if peer_path.is_file() else None
    if peer is None:
        print("error: self-test needs models/zai-org/GLM-5.2.json as the "
              "second model",
              file=sys.stderr)
        return 2

    ok = 0
    for name, mutate, needle, cross_model, base_key in cases:
        doc = json.loads(json.dumps(bases[base_key]))
        mutate(doc)
        tmp = root / "models" / f".self-test-{name}.json"
        try:
            tmp.write_text(json.dumps(doc))
            m = load_one(tmp)
            manifests = [m, peer] if cross_model else [m]
            errs, _warn = validate(manifests, root, partial=not cross_model)
        except ManifestError as exc:
            errs = [str(exc)]
        finally:
            tmp.unlink(missing_ok=True)
        if any(needle in e for e in errs):
            ok += 1
        else:
            print(f"{name}: expected a message containing {needle!r}, got:",
                  file=sys.stderr)
            for e in errs:
                print("  " + e, file=sys.stderr)
    # ── the path rule, checked directly ──────────────────────────────────
    # The loop above writes temporary rows as `models/.self-test-*.json`, and the
    # rule exempts dotfile stems (that is what keeps those fixtures loadable), so
    # a mutation could never observe it. Prove it where it is observable: three
    # shapes, one accepted and two refused.
    import dataclasses
    real = load_one(base_path)
    path_checks = [
        ("path_ok", real, ""),
        ("path_wrong_dir",
         dataclasses.replace(real, vault_dir="Some-Other-Dir"),
         "registry path does not match its vault block"),
        ("path_wrong_org",
         dataclasses.replace(real, vault_org="someone-else"),
         "registry path does not match its vault block"),
    ]
    for name, row, needle in path_checks:
        got = registry_path_error(row)
        if needle in got:
            ok += 1
        else:
            print(f"{name}: expected {needle!r} in {got!r}", file=sys.stderr)
    total = len(cases) + len(path_checks)

    # ── EMISSION: the recorded hash must reach the runtime ───────────────
    # A schema that validates a logits_hash nobody passes to the target is the
    # "declared and never consulted" failure this file was built to prevent, so
    # the assertion is on the EMITTED text, not on the dict.
    emit_base = load_one(phi4_path)
    emit_checks = []

    # 1. The reference target pins the placement and carries the hash.
    hashed = dataclasses.replace(
        emit_base,
        profiles={"nvfp4": dict(
            emit_base.profiles["nvfp4"],
            gates={"selfcheck": {"result": "pass", "date": "2026-12-02",
                                 "logits_hash": "0123456789abcdef"}})},
        vault_profile="nvfp4")
    emit_checks.append((
        "hash_reaches_the_target", hashed,
        'ENVIRONMENT "LSX_CPU_MOE=off;LSX_SELFCHECK_EXPECT_HASH=0123456789abcdef"'))

    # 2. No hash recorded (a declared debt) => no expected-hash claim, and no
    #    placement pin either: with nothing to compare, pinning the placement
    #    constrains a run without grading it. An empty LSX_SELFCHECK_EXPECT_HASH
    #    would parse as zero and fail every run, so the env must be absent.
    unhashed = dataclasses.replace(
        emit_base,
        profiles={"nvfp4": dict(
            emit_base.profiles["nvfp4"],
            gates={"selfcheck": {"result": "debt", "date": "2026-12-02"}})},
        vault_profile="nvfp4")
    emit_checks.append(("debt_emits_no_env", unhashed, None))

    for name, row, needle in emit_checks:
        cmake = emit_cmake([row])
        # Which line, if any, sets the environment on this row's selfcheck target.
        selfcheck = [t.name for t in row.targets() if t.form == "selfcheck"]
        assert len(selfcheck) == 1, f"{name}: expected one selfcheck target"
        env_lines = [ln for ln in cmake.splitlines()
                     if "ENVIRONMENT" in ln and selfcheck[0] in ln]
        if needle is None:
            if env_lines:
                print(f"{name}: expected NO environment on {selfcheck[0]}, got:",
                      file=sys.stderr)
                for line in env_lines:
                    print("  " + line, file=sys.stderr)
            else:
                ok += 1
            continue
        if any(needle in ln for ln in env_lines):
            ok += 1
        else:
            print(f"{name}: expected {needle!r} on {selfcheck[0]}", file=sys.stderr)
            for line in env_lines:
                print("  got: " + line, file=sys.stderr)
    total += len(emit_checks)

    # 3. A parity target's env override must reach CTest too. The parity
    #    emitter used to drop it, so a long-context gate's resource setting was
    #    declared in the manifest and silently absent from the test.
    parity_targets = [t.name for t in emit_base.targets() if t.form == "parity"]
    assert parity_targets, "parity_env_reaches_the_target: no parity target"
    parity_target = parity_targets[0]
    overrides = dict(emit_base.target_overrides)
    overrides[parity_target] = dict(
        overrides.get(parity_target, {}),
        env=["LSX_KIMI_EXPERT_CACHE_SLOTS=512"])
    parity_env_row = dataclasses.replace(emit_base, target_overrides=overrides)
    parity_cmake = emit_cmake([parity_env_row])
    parity_env_lines = [
        ln for ln in parity_cmake.splitlines()
        if "ENVIRONMENT" in ln and parity_target in ln]
    if any("LSX_KIMI_EXPERT_CACHE_SLOTS=512" in ln
           for ln in parity_env_lines):
        ok += 1
    else:
        print(f"parity_env_reaches_the_target: expected the override on "
              f"{parity_target}, got:", file=sys.stderr)
        for line in parity_env_lines:
            print("  got: " + line, file=sys.stderr)
    total += 1

    print(f"{ok}/{total} schema violations reported (base: "
          f"{base_path.name}, live)")
    return 0 if ok == total else 1


def declared_store_keys(manifests):
    """Every (org, model_dir, profile) the registry describes.

    The artifact store is keyed by the DIRECTORY triple, not by model_type: one
    model has several profile directories, and `ModelRow.vault_profile` carries
    only the preferred one. Asking the compiled table would therefore report every
    second profile as undeclared, so this reads the manifests, which is where the
    profiles actually are.
    """
    keys = set()
    for m in manifests:
        for profile in (m.profiles or {}):
            keys.add((m.vault_org, m.vault_dir, profile))
    return keys


@dataclass(frozen=True)
class StoreProblem:
    """One contradiction between the registry and the store.

    Structured, not a formatted string: a declared waiver has to match an
    IDENTITY (`kind` + `org/model[/profile]`), and a waiver that matched on text
    would silently stop matching the day a message grew a suffix.
    """
    kind: str          # "artifact" | "source" | "built_with_nothing"
    path: str          # "org/model" or "org/model/profile"
    detail: str = ""   # only for built_with_nothing, which names the model_type

    def render(self) -> str:
        if self.kind == "source":
            return f"{self.path} (source)"
        if self.kind == "built_with_nothing":
            return f"built_with_nothing: {self.detail}"
        if self.kind == "artifact_identity":
            base, _, fingerprint = self.path.rpartition("/")
            sha, _, size = fingerprint.partition(":")
            return (f"{base} (artifact.fb sha256={sha} bytes={size}; "
                    f"{self.detail})")
        if self.kind == "artifact_tree":
            base, _, fingerprint = self.path.rpartition("/")
            return f"{base} (tree_bytes={fingerprint}; {self.detail})"
        return self.path


@dataclass
class StoreReport:
    """The three-way answer of a store check.

    The old check had one bucket and made two mistakes with it: a store it could
    not describe was a failure (correct), and nine rows whose source directory
    holds no weights at all were silently green (not correct). A check must also
    be honest about the direction it cannot decide - a row whose artifact was
    reclaimed is a WARN, not a pass and not a failure.
    """
    fails: list[StoreProblem] = field(default_factory=list)  # contradictions
    warns: list[str] = field(default_factory=list)    # legal absences: exit 0
    empties: list[str] = field(default_factory=list)  # source dirs with no weights
    seen: int = 0                                     # artifact dirs actually read


def _source_has_weights(dir_path: Path) -> bool:
    """True when the checkpoint carries weights, in ANY subdirectory.

    Recursive on purpose: a diffusers-style checkpoint keeps its shards one level
    down (`transformer/*.safetensors`, `vision_encoder/model.safetensors` —
    measured on cosmos-edge, whose top level holds only configs and a tokenizer).
    A top-level-only probe called that model EMPTY and would have turned a real
    download into an "empty source" line.
    """
    try:
        return any(e.is_file() and e.name.endswith(".safetensors")
                   for e in dir_path.rglob("*.safetensors"))
    except OSError:
        return False


def check_store_rows(manifests, artifact_root: Path,
                     source_root: Path | None,
                     include_artifacts: bool = True) -> StoreReport:
    """The three-way report. Pure: takes roots, returns buckets, prints nothing.

    A directory without a readable `artifact.fb` is not a profile at all - it is
    the residue of an aborted conversion - and is not reported. Everything else is
    one of the six conditions in the design's §6.5 table.

    `include_artifacts=False` is the source-only half of the check (a CI job with
    downloads but no artifact store). It must skip BOTH artifact-side verdicts -
    the undeclared-artifact scan and the `built_with_nothing`/reclaimed pair -
    because without an artifact root every `built` row looks like a lie: measured
    2026-12-03, running the source half against `_none_` produced 15 bogus
    `built_with_nothing` failures for models whose trees are plainly there.
    """
    report = StoreReport()
    declared = declared_store_keys(manifests)
    seen = 0
    if include_artifacts:
        for org in sorted(artifact_root.iterdir()) if artifact_root.is_dir() else []:
            if not org.is_dir():
                continue
            for model in sorted(org.iterdir()):
                if not model.is_dir():
                    continue
                for prof in sorted(model.iterdir()):
                    if not prof.is_dir():
                        continue
                    if not (prof / "artifact.fb").is_file():
                        continue          # aborted conversion, not a profile
                    seen += 1
                    if (org.name, model.name, prof.name) not in declared:
                        report.fails.append(StoreProblem(
                            "artifact", f"{org.name}/{model.name}/{prof.name}"))
    report.seen = seen

    # A manifest's gate verdicts are evidence about one exact artifact.fb.
    # Directory existence alone let a re-conversion leave a green verdict
    # attached to bytes that no longer exist (the I3 finding). Verify the two
    # cheap, decisive properties of the flatbuffer itself: its SHA-256 and its
    # length. The tree's planes are described by that flatbuffer, so its digest
    # and byte count are the primary identity check. `tree_bytes` is checked
    # too (below), because a re-conversion can leave the flatbuffer untouched
    # while replacing the plane files it describes.
    #
    # The waiver fingerprint is the ACTUAL identity, not just the path: a
    # declaration for one stale conversion must not silently cover the next.
    if include_artifacts:
        for m in manifests:
            for prof, body in (m.profiles or {}).items():
                if body.get("status") != "built":
                    continue
                art = body.get("artifact") or {}
                fb = (artifact_root / m.vault_org / m.vault_dir / prof /
                      "artifact.fb")
                if not fb.is_file():
                    continue       # absence is the source/reclaimed half below
                try:
                    digest = hashlib.sha256()
                    with fb.open("rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            digest.update(chunk)
                    actual_sha = digest.hexdigest()
                    actual_bytes = fb.stat().st_size
                except OSError as e:
                    report.warns.append(
                        f"{m.vault_org}/{m.vault_dir}/{prof}: artifact.fb "
                        f"could not be read for identity verification: {e}")
                    continue
                recorded_sha = art.get("sha256", "")
                recorded_bytes = art.get("bytes")
                if (actual_sha != recorded_sha or
                        actual_bytes != recorded_bytes):
                    report.fails.append(StoreProblem(
                        "artifact_identity",
                        f"{m.vault_org}/{m.vault_dir}/{prof}/"
                        f"{actual_sha}:{actual_bytes}",
                        detail=(f"recorded sha256={recorded_sha} "
                                f"bytes={recorded_bytes}")))

                # `tree_bytes` is the other half of the identity record: an
                # artifact.fb can stay byte-identical while a re-conversion
                # leaves different plane files behind. Stat every regular file
                # (no content read) and compare the measured tree size. This is
                # deliberately independent of the artifact.fb verdict so a
                # stale size field is not hidden behind a stale digest.
                recorded_tree = art.get("tree_bytes")
                if isinstance(recorded_tree, int) and recorded_tree > 0:
                    try:
                        actual_tree = sum(
                            f.stat().st_size for f in fb.parent.rglob("*")
                            if f.is_file())
                    except OSError as e:
                        report.warns.append(
                            f"{m.vault_org}/{m.vault_dir}/{prof}: tree "
                            f"could not be measured for tree_bytes "
                            f"verification: {e}")
                        continue
                    if actual_tree != recorded_tree:
                        report.fails.append(StoreProblem(
                            "artifact_tree",
                            f"{m.vault_org}/{m.vault_dir}/{prof}/"
                            f"{actual_tree}",
                            detail=f"recorded tree_bytes={recorded_tree}"))

    # The source half, when a source store is mounted. Without one the two
    # conditions that need it are SKIPPED and said so out loud - a check that
    # cannot decide must not read as a pass.
    if source_root is not None and source_root.is_dir():
        declared_src = {(m.vault_org, m.vault_dir) for m in manifests}
        for org in sorted(source_root.iterdir()):
            if not org.is_dir():
                continue
            for model in sorted(org.iterdir()):
                if not model.is_dir():
                    continue
                if not _source_has_weights(model):
                    continue          # counted as EMPTY below, not as undeclared
                if (org.name, model.name) not in declared_src:
                    report.fails.append(StoreProblem(
                        "source", f"{org.name}/{model.name}"))
        for m in manifests:
            src = source_root / m.vault_org / m.vault_dir
            if src.is_dir() and not _source_has_weights(src):
                report.empties.append(m.model_type)

        # `built` is a claim about a tree. `artifact.fb` present is the tree; a
        # source dir with weights is the material to rebuild it. Neither = an
        # unfalsifiable claim, which is a FAIL. Artifact absent but the source is
        # present = reclaimed, which is a WARN: a 900 GB tree may be deleted on
        # purpose. Skipped in the source-only half, which cannot see an artifact
        # and would call every built row a lie.
        for m in (manifests if include_artifacts else ()):
            for prof, body in (m.profiles or {}).items():
                if body.get("status") != "built":
                    continue
                art = artifact_root / m.vault_org / m.vault_dir / prof
                if (art / "artifact.fb").is_file():
                    continue
                src = source_root / m.vault_org / m.vault_dir
                if _source_has_weights(src):
                    report.warns.append(
                        f"{m.vault_org}/{m.vault_dir}/{prof} (reclaimed: "
                        f"artifact absent, source present)")
                else:
                    report.fails.append(StoreProblem(
                        "built_with_nothing", f"{m.model_type}/{prof}",
                        detail=(f"{m.model_type}/{prof} claims built, but "
                                f"neither an artifact nor a source tree exists")))
    else:
        report.warns.append(
            "source store not mounted: the source half of this check (undeclared "
            "downloads, empty sources, unfalsifiable `built` rows) was SKIPPED")

    # A declared profile whose directory is absent is only worth a WARN when the
    # row claims it is BUILT — that is the reclaimed case above. A `not-built`
    # profile has no directory by definition (measured 2026-12-03: 43 of the 58
    # declared profiles are `not-built` and have no tree), so warning about each
    # would bury the one line that matters under 43 expected states.
    return report


STORE_DRIFT_FILE = "store_drift.json"


@dataclass(frozen=True)
class DriftWaiver:
    kind: str
    path: str
    reason: str
    owner: str = ""     # who is expected to close it


class DriftWaiverError(Exception):
    pass


def load_drift_waivers(root: Path) -> list[DriftWaiver]:
    """Declared, accepted store drift: `tools/store_drift.json`.

    A contradiction on disk that nobody has decided about is a FAIL, and it must
    stay one - that is the whole point of the check. But a host accumulates
    downloads nobody catalogued yet, and a `fast` guard that is red for them
    fails every unrelated ingestion in the meantime, which is how a real
    contradiction learns to look normal. So a KNOWN contradiction may be
    DECLARED here with a reason and an owner, the same way a model row declares
    `golden_debt`; the check reads the declaration and prints it as WAIVED.

    Both directions are enforced: an entry that no longer matches anything on
    disk is a FAIL ("stale waiver"). Landing the row that fixes it therefore
    forces the waiver's removal instead of leaving a claim that silently outlives
    its subject.

    A missing file is not an error: a tree with a clean store has nothing to
    declare.
    """
    path = root / "tools" / STORE_DRIFT_FILE
    if not path.is_file():
        return []
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise DriftWaiverError(f"{path}: {e}") from e
    if not isinstance(doc, dict) or not isinstance(doc.get("entries"), list):
        raise DriftWaiverError(
            f"{path}: expected an object with an 'entries' list")
    out = []
    for i, raw in enumerate(doc["entries"]):
        where = f"{path}: entries[{i}]"
        if not isinstance(raw, dict):
            raise DriftWaiverError(f"{where}: expected an object")
        unknown = sorted(set(raw) - {"kind", "path", "reason", "owner"})
        if unknown:
            raise DriftWaiverError(f"{where}: unknown field(s) {unknown}")
        kind = raw.get("kind")
        if kind not in ("artifact", "source", "artifact_identity",
                        "artifact_tree"):
            # `built_with_nothing` is NOT waivable on purpose: it says a row
            # claims a tree that does not exist, which is a lie in the registry,
            # not an undecided download. A waiver there would hide the one
            # contradiction the registry itself is responsible for.
            raise DriftWaiverError(
                f"{where}: kind must be 'artifact', 'source', "
                f"'artifact_identity' or 'artifact_tree' (a "
                f"'built_with_nothing' claim is a registry defect and cannot "
                f"be waived)")
        p = raw.get("path")
        expected_parts = {"source": 2, "artifact": 3,
                          "artifact_identity": 4,
                          "artifact_tree": 4}[kind]
        if not isinstance(p, str) or len(p.split("/")) != expected_parts:
            raise DriftWaiverError(
                f"{where}: path must be 'org/model' for kind 'source', "
                f"'org/model/profile' for kind 'artifact', "
                f"'org/model/profile/<sha256>:<bytes>' for kind "
                f"'artifact_identity', and "
                f"'org/model/profile/<tree_bytes>' for kind 'artifact_tree'")
        if kind == "artifact_identity":
            fingerprint = p.rsplit("/", 1)[-1]
            sha, sep, size = fingerprint.partition(":")
            if (not re.fullmatch(r"[0-9a-f]{64}", sha)
                    or sep != ":" or not size.isdigit()
                    or int(size) <= 0):
                raise DriftWaiverError(
                    f"{where}: artifact_identity path must end with the "
                    f"measured '<sha256>:<bytes>' fingerprint, got "
                    f"{fingerprint!r}")
        if kind == "artifact_tree":
            fingerprint = p.rsplit("/", 1)[-1]
            if not fingerprint.isdigit() or int(fingerprint) <= 0:
                raise DriftWaiverError(
                    f"{where}: artifact_tree path must end with the measured "
                    f"tree_bytes integer, got {fingerprint!r}")
        reason = raw.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise DriftWaiverError(
                f"{where}: a waiver without a reason is a silenced failure")
        out.append(DriftWaiver(kind, p, reason.strip(), raw.get("owner", "")))
    return out


@dataclass
class StoreVerdict:
    """The report after the declared waivers are applied."""
    unwaived: list[StoreProblem] = field(default_factory=list)
    waived: list[tuple[StoreProblem, DriftWaiver]] = field(default_factory=list)
    # A waiver whose subject is now DESCRIBED by a row: the fix landed, so the
    # declaration must go. This is the "both directions" half of the mechanism.
    stale: list[DriftWaiver] = field(default_factory=list)
    # A waiver whose subject is simply not on THIS host. Not a failure: the store
    # is a per-machine mirror, so a clean CI checkout legitimately lacks the drift
    # a developer's box has. Absence is not a fix, and treating it as one would
    # make the guard red on the very hosts that have nothing wrong.
    absent: list[DriftWaiver] = field(default_factory=list)
    warns: list[str] = field(default_factory=list)
    empties: list[str] = field(default_factory=list)
    seen: int = 0

    @property
    def ok(self) -> bool:
        return not self.unwaived and not self.stale


def apply_waivers(report: StoreReport, waivers: list[DriftWaiver],
                  declared_artifacts: set[tuple[str, str, str]] | None = None,
                  declared_sources: set[tuple[str, str]] | None = None
                  ) -> StoreVerdict:
    """Split the report's contradictions into decided and undeclared ones.

    Pure, so the self-test can drive it without a store on disk. `declared_*` are
    what the REGISTRY says exists; they are how a waiver is told apart from one
    whose subject this host simply does not hold.
    """
    by_key = {(w.kind, w.path): w for w in waivers}
    verdict = StoreVerdict(warns=list(report.warns), empties=list(report.empties),
                           seen=report.seen)
    used = set()
    for problem in report.fails:
        key = (problem.kind, problem.path)
        waiver = by_key.get(key)
        if waiver is None:
            verdict.unwaived.append(problem)
        else:
            used.add(key)
            verdict.waived.append((problem, waiver))

    for waiver in waivers:
        if (waiver.kind, waiver.path) in used:
            continue
        covered = False
        if (waiver.kind in ("artifact_identity", "artifact_tree")
                and declared_artifacts is not None):
            # The path carries the measured actual fingerprint; the registry
            # key is only its first three segments.
            covered = (tuple(waiver.path.split("/")[:3])
                       in declared_artifacts)
        elif waiver.kind == "artifact" and declared_artifacts is not None:
            covered = tuple(waiver.path.split("/")) in declared_artifacts
        elif waiver.kind == "source" and declared_sources is not None:
            covered = tuple(waiver.path.split("/")) in declared_sources
        (verdict.stale if covered else verdict.absent).append(waiver)
    return verdict


def store_drift(manifests, artifact_root: Path, source_root: Path | None = None):
    """The FAIL bucket and the number of artifact directories read.

    Kept as a thin wrapper so the one-way callers keep working; the three-way
    answer is `check_store_rows`.
    """
    report = check_store_rows(manifests, artifact_root, source_root)
    return report.fails, report.seen


def check_store(manifests, artifact_root: Path,
                source_root: Path | None = None,
                source_only: bool = False,
                waivers: list[DriftWaiver] | None = None) -> int:
    """Print the verdict; exit 1 on any UNDECLARED contradiction.

    Printed in a fixed order - FAIL, WARN, WAIVED, EMPTY - so an operator reading
    the tail of a CI log sees what stops the build first and the informational
    lines last. A waived contradiction is printed on every run: a declaration
    that stopped being visible would be indistinguishable from a fix.
    """
    report = check_store_rows(manifests, artifact_root, source_root,
                              include_artifacts=not source_only)
    # A waiver belongs to the half that produced it: an `artifact` waiver is
    # meaningless (and would read as stale) when only the source store was
    # scanned.
    applicable = [w for w in (waivers or [])
                  if not source_only or w.kind == "source"]
    verdict = apply_waivers(
        report, applicable,
        declared_artifacts=declared_store_keys(manifests),
        declared_sources={(m.vault_org, m.vault_dir) for m in manifests})
    if not source_only:
        print(f"artifact directories read: {verdict.seen}")
        if not verdict.seen:
            print("error: no artifact directory was read, so this check proves "
                  "nothing (is the store empty?)", file=sys.stderr)
            return 1

    for problem in verdict.unwaived:
        print(f"FAIL {problem.render()}", file=sys.stderr)
    for waiver in verdict.stale:
        print(f"FAIL stale waiver {waiver.kind} {waiver.path} in tools/"
              f"{STORE_DRIFT_FILE}: nothing on disk matches it any more, so the "
              f"declaration outlived its subject - remove it", file=sys.stderr)
    for line in verdict.warns:
        print(f"WARN {line}", file=sys.stderr)
    for problem, waiver in verdict.waived:
        owner = f" [{waiver.owner}]" if waiver.owner else ""
        print(f"WAIVED {problem.render()}: {waiver.reason}{owner}")
    for waiver in verdict.absent:
        print(f"NOTE waiver {waiver.kind} {waiver.path} is not present on this "
              f"host (nothing to waive here)")
    for name in verdict.empties:
        print(f"EMPTY {name} (source dir present, no *.safetensors)")
    if verdict.empties:
        print(f"{len(verdict.empties)} row(s) have no weights on this host; they "
              f"are named above rather than counted as passing")
    if verdict.ok:
        if verdict.waived:
            print(f"every contradiction is either fixed or declared in tools/"
                  f"{STORE_DRIFT_FILE} ({len(verdict.waived)} declared)")
        else:
            print("every artifact directory and downloaded source is described "
                  "by a manifest row")
        return 0
    print(f"error: {len(verdict.unwaived)} undeclared contradiction(s) and "
          f"{len(verdict.stale)} stale waiver(s) (a stale one is a waiver whose "
          f"path the registry now describes: the fix landed, remove the entry)",
          file=sys.stderr)
    return 1


def store_check_selftest(root: Path, manifests):
    """Every verdict of the store check, against synthetic stores.

    A check that only ever sees a clean store has not been shown to reject
    anything, and a check that only rejects one direction has not been shown to be
    honest about the other: a contradiction must FAIL, a legal absence must WARN,
    a source dir with no weights must be NAMED, a DECLARED contradiction must be
    waived and still printed, and a declaration that outlived its subject must
    FAIL.
    """
    import dataclasses
    try:
        m = load_one(root / "models" / "RecursiveSI" / "flint.json")
    except ManifestError as e:
        print(f"error: store self-test could not load its base row: {e}",
              file=sys.stderr)
        return 2
    # The row only has to carry the vault triple and its profile names; the store
    # check reads nothing else, so the real row is adapted rather than re-validated
    # (a synthetic row would not survive load_one's schema, which is the point).
    m = dataclasses.replace(m, vault_org="SelftestOrg",
                            vault_dir="SelftestModel",
                            profiles={"nvfp4": m.profiles["nvfp4"]})

    built_row_without_tree = dataclasses.replace(
        m, model_type="built_with_nothing", vault_org="NoOrg",
        vault_dir="NoSuchModel")
    # A profile entry is a plain dict (parse_profiles builds them), not a
    # dataclass: `profiles` is what `built` is read from.
    built_row_without_tree.profiles = {
        "nvfp4": dict(m.profiles["nvfp4"], status="built")}
    built_row_reclaimed = dataclasses.replace(
        built_row_without_tree, model_type="reclaimed",
        vault_org="SelftestOrg", vault_dir="SelftestModel")
    built_row_reclaimed.profiles = {
        "bf16": dict(m.profiles["nvfp4"], status="built")}

    cases = []

    def check(name, got, want):
        cases.append((name, got, want))

    with tempfile.TemporaryDirectory() as td, \
            tempfile.TemporaryDirectory() as sd, \
            tempfile.TemporaryDirectory() as id_:
        store = Path(td)
        source_store = Path(sd)
        # The two `built` cases are judged on their OWN store and source: the
        # shared fixtures below deliberately contain undeclared trees, which are
        # failures, and a case that inherited them would grade the wrong state.
        isolated_store = Path(id_) / "artifacts"
        isolated_source = Path(id_) / "source"
        isolated_store.mkdir()
        isolated_source.mkdir()

        def mk(org, model, prof, with_artifact=True):
            d = store / org / model / prof
            d.mkdir(parents=True, exist_ok=True)
            if with_artifact:
                shutil.copyfile(root / "models" / "RecursiveSI" / "flint.json",
                                d / "artifact.fb")
            return d

        def mk_source(org, model, with_weights=True):
            d = source_store / org / model
            d.mkdir(parents=True, exist_ok=True)
            if with_weights:
                (d / "model.safetensors").write_bytes(b"x")
            return d

        def observe(rows=None):
            return check_store_rows(rows or [m], store, source_store)

        def rendered(report):
            return [p.render() for p in report.fails]

        def verdict(rows=None, waivers=()):
            return apply_waivers(observe(rows), list(waivers))

        # --- The three buckets ---------------------------------------------
        mk("SelftestOrg", "SelftestModel", "nvfp4")             # declared
        mk_source("SelftestOrg", "SelftestModel")               # source present
        check("declared", rendered(observe()), [])
        mk("OtherOrg", "OtherModel", "nvfp4")                   # undeclared tree
        check("undeclared_tree_fails", rendered(observe()),
              ["OtherOrg/OtherModel/nvfp4"])

        def observe_isolated(rows):
            return check_store_rows(rows, isolated_store, isolated_source)

        # --- Artifact identity: the digest and bytes are part of the claim ----
        identity_store = Path(id_) / "identity-artifacts"
        identity_source = Path(id_) / "identity-source"
        identity_store.mkdir()
        identity_source.mkdir()
        identity_payload = b"identity-v1\n"
        identity_dir = identity_store / "IdentityOrg" / "IdentityModel" / "nvfp4"
        identity_dir.mkdir(parents=True)
        (identity_dir / "artifact.fb").write_bytes(identity_payload)
        identity_row = dataclasses.replace(
            m, model_type="identity", vault_org="IdentityOrg",
            vault_dir="IdentityModel")
        identity_row.profiles = {
            "nvfp4": dict(
                m.profiles["nvfp4"], status="built",
                artifact={"sha256": hashlib.sha256(identity_payload).hexdigest(),
                          "bytes": len(identity_payload)})}
        check("artifact_identity_match",
              [p.render() for p in check_store_rows(
                  [identity_row], identity_store, identity_source).fails], [])

        (identity_dir / "artifact.fb").write_bytes(b"identity-v2-longer\n")
        identity_report = check_store_rows(
            [identity_row], identity_store, identity_source)
        check("artifact_identity_mismatch_fails",
              [p.kind for p in identity_report.fails],
              ["artifact_identity"])
        identity_problem = identity_report.fails[0]
        identity_waiver = DriftWaiver(
            "artifact_identity", identity_problem.path, "legacy", "selftest")
        v = apply_waivers(
            identity_report, [identity_waiver],
            declared_artifacts={("IdentityOrg", "IdentityModel", "nvfp4")},
            declared_sources=set())
        check("artifact_identity_waiver_admits_declared",
              (len(v.unwaived), len(v.waived), len(v.stale), v.ok),
              (0, 1, 0, True))

        # A new conversion is a NEW identity, so the old waiver no longer
        # applies. The fixed path then has to go through its gates again.
        (identity_dir / "artifact.fb").write_bytes(b"identity-v3-after-waiver\n")
        changed = check_store_rows(
            [identity_row], identity_store, identity_source)
        v = apply_waivers(
            changed, [identity_waiver],
            declared_artifacts={("IdentityOrg", "IdentityModel", "nvfp4")},
            declared_sources=set())
        check("artifact_identity_waiver_is_fingerprint_scoped",
              (len(v.unwaived), len(v.stale), v.ok), (1, 1, False))

        fixed_payload = b"identity-v3-after-waiver\n"
        fixed_row = dataclasses.replace(
            m, model_type="identity", vault_org="IdentityOrg",
            vault_dir="IdentityModel")
        fixed_row.profiles = {
            "nvfp4": dict(
                m.profiles["nvfp4"], status="built",
                artifact={"sha256": hashlib.sha256(fixed_payload).hexdigest(),
                          "bytes": len(fixed_payload)})}
        v = apply_waivers(
            check_store_rows([fixed_row], identity_store, identity_source),
            [identity_waiver],
            declared_artifacts={("IdentityOrg", "IdentityModel", "nvfp4")},
            declared_sources=set())
        check("artifact_identity_fixed_path_makes_waiver_stale",
              (len(v.unwaived), len(v.stale), v.ok), (0, 1, False))

        check("built_with_nothing_fails",
              [p.render() for p in observe_isolated([built_row_without_tree])
               .fails],
              ["built_with_nothing: built_with_nothing/nvfp4 claims built, but "
               "neither an artifact nor a source tree exists"])
        (isolated_source / "SelftestOrg" / "SelftestModel").mkdir(parents=True)
        (isolated_source / "SelftestOrg" / "SelftestModel" /
         "model.safetensors").write_bytes(b"x")
        reported = observe_isolated([built_row_reclaimed])
        check("reclaimed_warns", rendered(reported), [])
        check("reclaimed_is_named",
              len([w for w in reported.warns if "reclaimed" in w]), 1)
        # A source dir with no *.safetensors is named, not silently accepted.
        mk_source("SelftestOrg", "SelftestEmpty", with_weights=False)
        empty_row = dataclasses.replace(m, model_type="SelftestEmpty",
                                        vault_dir="SelftestEmpty")
        check("empty_source_is_named",
              observe(rows=[m, empty_row]).empties, ["SelftestEmpty"])
        # An undeclared DOWNLOAD fails, exactly like an undeclared artifact.
        mk_source("OtherOrg", "OtherDownload")
        check("undeclared_source_fails",
              [x for x in rendered(observe()) if x.endswith("(source)")],
              ["OtherOrg/OtherDownload (source)"])
        # Removed again so the waiver cases below have exactly ONE
        # contradiction to reason about; a case that inherits an extra one grades
        # arithmetic, not behaviour.
        shutil.rmtree(source_store / "OtherOrg" / "OtherDownload")
        # A crashed conversion (a directory with no artifact.fb) is not a profile.
        (store / "SelftestOrg" / "SelftestModel" / "nvfp4").rename(
            store / "SelftestOrg" / "SelftestModel" / "half")
        (store / "SelftestOrg" / "SelftestModel" / "half" /
         "artifact.fb").unlink()
        check("aborted_ignored",
              [x for x in rendered(observe()) if "half" in x], [])

        # --- Declared waivers, both directions ------------------------------
        # A waiver turns a known contradiction into a printed, non-fatal line.
        w = DriftWaiver("artifact", "OtherOrg/OtherModel/nvfp4", "known", "op")
        v = verdict(waivers=[w])
        check("waiver_admits_declared",
              (len(v.unwaived), len(v.waived), len(v.stale), v.ok),
              (0, 1, 0, True))
        check("waiver_keeps_it_visible", v.waived[0][0].render(),
              "OtherOrg/OtherModel/nvfp4")

        # A waiver that names something else neither silences this one nor makes
        # itself stale - its subject simply is not here (a clean CI checkout is
        # exactly this: no drift, so nothing to waive and nothing to fix).
        v = verdict(waivers=[DriftWaiver("artifact", "OtherOrg/Elsewhere/nvfp4",
                                         "known")])
        check("waiver_for_another_path_does_not_apply",
              (len(v.unwaived), len(v.stale), len(v.absent), v.ok),
              (1, 0, 1, False))

        # THE BOTH-DIRECTIONS HALF. A waiver whose path the registry now DESCRIBES
        # means the fix landed, so the declaration must go. Modelled by making the
        # covered row a real manifest row and dropping the on-disk drift.
        (store / "OtherOrg" / "OtherModel" / "nvfp4" / "artifact.fb").unlink()
        (store / "OtherOrg" / "OtherModel" / "nvfp4").rmdir()
        covered_row = dataclasses.replace(m, model_type="OtherModel",
                                          vault_org="OtherOrg",
                                          vault_dir="OtherModel")
        covered = check_store_rows([m, covered_row], store, source_store)
        v = apply_waivers(covered, [w],
                          declared_artifacts=declared_store_keys(
                              [m, covered_row]),
                          declared_sources={("SelftestOrg", "SelftestModel"),
                                            ("OtherOrg", "OtherModel")})
        check("waiver_for_a_fixed_path_is_stale",
              (len(v.unwaived), len(v.stale), len(v.absent), v.ok),
              (0, 1, 0, False))
        # ... while a waiver whose path this host does not hold at all is only a
        # note, because absence from one store is not evidence of a fix.
        v = apply_waivers(covered, [w],
                          declared_artifacts=declared_store_keys([m]),
                          declared_sources={("SelftestOrg", "SelftestModel")})
        check("waiver_absent_from_this_host_is_not_a_failure",
              (len(v.unwaived), len(v.stale), len(v.absent), v.ok),
              (0, 0, 1, True))

        # Kind matters: a SOURCE waiver does not cover the ARTIFACT of the same
        # path (different contradictions, different fixes).
        mk_source("OtherOrg", "OtherDownload")
        v = verdict(waivers=[DriftWaiver("source", "OtherOrg/OtherDownload",
                                         "known")])
        check("waiver_matches_its_kind",
              (len(v.unwaived), len(v.waived), v.ok), (0, 1, True))
        v = verdict(waivers=[DriftWaiver("artifact", "OtherOrg/OtherDownload",
                                         "known")])
        check("wrong_kind_does_not_apply",
              (len(v.unwaived), len(v.waived), v.ok), (1, 0, False))
        shutil.rmtree(source_store / "OtherOrg" / "OtherDownload")

        # --- The source-only half does not judge the artifact half -----------
        # Measured 2026-12-03: run against a source store alone, every `built` row
        # looked like `built_with_nothing` (15 bogus failures) and every artifact
        # waiver looked stale. Neither half may report on the other.
        src_only = check_store_rows([built_row_without_tree], Path(id_),
                                    isolated_source, include_artifacts=False)
        check("source_only_skips_built_with_nothing",
              [p.render() for p in src_only.fails
               if p.kind == "built_with_nothing"], [])

        # --- The declaration file itself ------------------------------------
        def waiver_file(body, name="waiverroot"):
            d = Path(id_) / name
            (d / "tools").mkdir(parents=True, exist_ok=True)
            (d / "tools" / STORE_DRIFT_FILE).write_text(json.dumps(body))
            return d

        check("no_file_means_no_waivers",
              load_drift_waivers(Path(id_) / "absent"), [])
        ok_root = waiver_file({"entries": [
            {"kind": "source", "path": "a/b", "reason": "r", "owner": "o"}]})
        check("file_loads",
              [(x.kind, x.path) for x in load_drift_waivers(ok_root)],
              [("source", "a/b")])
        identity_root = waiver_file({"entries": [{
            "kind": "artifact_identity",
            "path": "a/b/nvfp4/" + "ab" * 32 + ":123",
            "reason": "legacy", "owner": "o"}]}, "identityok")
        check("artifact_identity_waiver_loads",
              [(x.kind, x.path) for x in load_drift_waivers(identity_root)],
              [("artifact_identity", "a/b/nvfp4/" + "ab" * 32 + ":123")])
        tree_root = waiver_file({"entries": [{
            "kind": "artifact_tree", "path": "a/b/nvfp4/123456",
            "reason": "tree drift", "owner": "o"}]}, "treeok")
        check("artifact_tree_waiver_loads",
              [(x.kind, x.path) for x in load_drift_waivers(tree_root)],
              [("artifact_tree", "a/b/nvfp4/123456")])

        def rejects(body, name):
            try:
                load_drift_waivers(waiver_file(body, name))
            except DriftWaiverError:
                return True
            return False

        check("built_with_nothing_not_waivable", rejects({"entries": [
            {"kind": "built_with_nothing", "path": "a/b", "reason": "r"}]},
            "r1"), True)
        check("waiver_without_reason_rejected", rejects({"entries": [
            {"kind": "source", "path": "a/b"}]}, "r2"), True)
        check("source_waiver_needs_two_segments", rejects({"entries": [
            {"kind": "source", "path": "a/b/c", "reason": "r"}]}, "r3"), True)
        check("artifact_waiver_needs_three_segments", rejects({"entries": [
            {"kind": "artifact", "path": "a/b", "reason": "r"}]}, "r4"), True)
        check("artifact_identity_waiver_needs_four_segments",
              rejects({"entries": [{
                  "kind": "artifact_identity",
                  "path": "a/b/" + "ab" * 32 + ":123",
                  "reason": "r"}]}, "r4b"), True)
        check("artifact_identity_waiver_needs_a_real_fingerprint",
              rejects({"entries": [{
                  "kind": "artifact_identity",
                  "path": "a/b/nvfp4/not-a-fingerprint",
                  "reason": "r"}]}, "r4c"), True)
        check("artifact_tree_waiver_needs_a_real_size",
              rejects({"entries": [{
                  "kind": "artifact_tree",
                  "path": "a/b/nvfp4/0",
                  "reason": "r"}]}, "r4d"), True)
        check("unknown_field_rejected", rejects({"entries": [
            {"kind": "source", "path": "a/b", "reason": "r", "why": "x"}]},
            "r5"), True)

        ok = 0
        for name, got, want in cases:
            if got == want:
                ok += 1
            else:
                print(f"error: store self-test {name}: expected {want!r}, "
                      f"got {got!r}", file=sys.stderr)
        print(f"{ok}/{len(cases)} store-check behaviours proven")
        return 0 if ok == len(cases) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--header")
    ap.add_argument("--cmake")
    ap.add_argument("--registry")
    ap.add_argument("--docs")
    ap.add_argument("--matrix", metavar="PATH",
                    help="update the generated verification-class summary block "
                         "in docs/SELFCHECK_MATRIX.md (or another path)")
    ap.add_argument("--check", action="store_true",
                    help="regenerate the committed docs and fail on drift")
    ap.add_argument("--strict", action="store_true",
                    help="also fail on a test file no manifest claims "
                         "(run with --check once every model is manifested)")
    ap.add_argument("--self-test", action="store_true",
                    help="mutate a live manifest and assert every schema rule "
                         "is reported")
    ap.add_argument("--check-store", action="store_true",
                    help="fail an artifact directory that no manifest row "
                         "describes (needs --artifact-root or "
                         "LSX_ARTIFACT_ROOT)")
    ap.add_argument("--store-self-test", action="store_true",
                    help="prove --check-store reports an undeclared profile and "
                         "ignores an aborted conversion")
    ap.add_argument("--artifact-root",
                    help="the converted-artifact store; defaults to "
                         "LSX_ARTIFACT_ROOT")
    ap.add_argument("--diff-cmake", metavar="BASELINE_JSON")
    ap.add_argument("--print-model-rows", action="store_true")
    ap.add_argument("--print-non-model-tests", action="store_true")
    ap.add_argument("--check-store-source", action="store_true",
                    help="run only the SOURCE half of the store check (a CI job "
                         "with downloads but no artifact store)")
    ap.add_argument("--validate-forge-flags", action="store_true",
                    help="assert every row's forge_flag is declared by the "
                         "binary AND wired to a converter (exit 2 on a gap)")
    ap.add_argument("--print-model-targets", metavar="MODEL_TYPE",
                    help="print the targets one manifest row claims, one per "
                         "line, in stage then name order (exit 1 if unknown)")
    ap.add_argument("--verify-source-classes", action="store_true",
                    help="compare every row's declared source_class against the "
                         "checkpoint's config.json")
    ap.add_argument("--check-source-class-declarations", action="store_true",
                    help="fail when the set of rows with no source_class grows "
                         "beyond tools/source_class_baseline.json, or when a "
                         "baseline entry is fixed and must be removed")
    ap.add_argument("--source-root",
                    help="the checkpoint store; defaults to LSX_SOURCE_ROOT")
    ap.add_argument("--list-forge-flags", action="store_true",
                    help="one '<model_type>\\t<forge_flag>' per row, for the "
                         "check that every flag exists in the binary")
    ap.add_argument("--print-selfcheck-targets", action="store_true",
                    help="one Paris SelfCheck target per line, for a serial sweep")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()

    if args.self_test:
        return self_test(root)

    if args.store_self_test:
        manifests = load_manifests(root)
        return store_check_selftest(root, manifests)

    if args.check_store or args.check_store_source:
        store = args.artifact_root or os.environ.get("LSX_ARTIFACT_ROOT")
        source = args.source_root or os.environ.get("LSX_SOURCE_ROOT")
        if not args.check_store_source and not store:
            print("skip: no artifact store (set LSX_ARTIFACT_ROOT or "
                  "--artifact-root)", file=sys.stderr)
            return 4
        if args.check_store_source and not source:
            print("skip: no source store (set LSX_SOURCE_ROOT or "
                  "--source-root)", file=sys.stderr)
            return 4
        manifests = load_manifests(root)
        try:
            waivers = load_drift_waivers(root)
        except DriftWaiverError as e:
            # A malformed declaration is a configure-style error, not a store
            # verdict: it must fail the same way on every host, store or not.
            print(f"error: {e}", file=sys.stderr)
            return 2
        return check_store(manifests,
                           Path(store).resolve() if store else root / "_none_",
                           Path(source).resolve() if source else None,
                           source_only=args.check_store_source,
                           waivers=waivers)

    if args.check_source_class_declarations:
        # No store needed: this compares the registry's own declarations to the
        # dated baseline, so it runs on a clean CI checkout.
        return check_source_class_declarations(load_manifests(root), root)

    if args.print_non_model_tests:
        for name in non_model_tests(root):
            print(name)
        return 0

    if args.print_model_targets:
        manifests = load_manifests(root)
        for m in manifests:
            if m.model_type != args.print_model_targets:
                continue
            for t in sorted(m.targets(),
                            key=lambda x: (STAGES.index(x.stage), x.name)):
                print(t.name)
            return 0
        print(f"unknown model_type: {args.print_model_targets}", file=sys.stderr)
        return 1

    try:
        manifests = load_manifests(root)
        errors, warnings = validate(manifests, root,
                                    strict_orphans=args.strict)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if warnings:
        print(f"{len(warnings)} warning(s):", file=sys.stderr)
        for w in warnings[:5]:
            print(f"warning: {w}", file=sys.stderr)
        if len(warnings) > 5:
            print(f"warning: ... and {len(warnings) - 5} more "
                  f"(run with --check to see them all)", file=sys.stderr)
    if warnings and args.strict:
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
    if errors:
        print(f"{len(errors)} manifest error(s):", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        return 2

    # A row that names a flag the binary does not declare documents a command
    # nobody can run (`--gigachat4-708b` vs `--gigachat4_708b`, measured
    # 2026-12-03). The check lives here, next to the manifests, because the
    # generator already reads apps/ text and a C++ test would need a second,
    # hand-written flag-to-field list to do the same job.
    flag_problems = validate_forge_flags(manifests, root / "apps")
    if flag_problems:
        for p in flag_problems:
            print(f"error: {p}", file=sys.stderr)
        return 2

    if args.list_forge_flags:
        return print_forge_flags(manifests)

    if args.validate_forge_flags:
        # The same check the block above just passed, stated as a result instead
        # of an exit code: a test that only ever sees a green configure step
        # cannot tell a live check from a removed one.
        print(f"forge_flag: {len(manifests)} rows, every flag is declared by the "
              f"binary and reaches its selector")
        return 0

    if args.verify_source_classes:
        # Exit 4 when the store is not mounted: "nothing to verify" must not read
        # as "everything verified" (the same honesty rule --check-store follows).
        src = args.source_root or os.environ.get("LSX_SOURCE_ROOT")
        if not src:
            print("skip: no checkpoint store (set LSX_SOURCE_ROOT or "
                  "--source-root)", file=sys.stderr)
            return 4
        return verify_source_classes(manifests, Path(src).resolve())

    if args.print_selfcheck_targets:
        # Exists so a sweep is derived from the manifests instead of a hand-typed
        # regex: the 2026-11-07 audit found a hand-written filter that silently
        # omitted 15 of the 37 SelfCheck targets, and an omitted gate reads exactly
        # like a passing one. Sorted by model_type so a diff is stable.
        for m in sorted(manifests, key=lambda x: x.model_type):
            for t in m.stages.get("selfcheck", []):
                print(t)
        return 0

    if args.print_model_rows:
        for m in sorted(manifests, key=lambda x: x.model_type):
            values = row_values(m)
            print("\t".join(str(values[f]) if values[f] is not None else ""
                            for f in ROW_FIELDS))
        return 0

    if args.header:
        write(args.header, emit_header(manifests))
    if args.cmake:
        write(args.cmake, emit_cmake(manifests))
    if args.registry:
        write(args.registry, emit_registry(manifests))
    if args.docs:
        write(args.docs, emit_docs(manifests, perf_baseline(root)))
    if args.matrix:
        mpath = Path(args.matrix)
        existing = mpath.read_text() if mpath.is_file() else "# SelfCheck matrix\n"
        write(mpath, render_selfcheck_matrix(existing, manifests))

    if args.check:
        rc = 0
        # The declaration file is a repository artifact, so its SYNTAX is checked
        # without any store mounted: a typo in tools/store_drift.json must fail on
        # every host, not only on one that happens to have the drift. Whether each
        # entry still matches disk is --check-store's job (it needs the store).
        try:
            load_drift_waivers(root)
        except DriftWaiverError as e:
            print(f"error: {e}", file=sys.stderr)
            rc = 1
        docs = root / "docs" / "MODELS.md"
        want = emit_docs(manifests, perf_baseline(root))
        got = docs.read_text() if docs.is_file() else ""
        if got != want:
            print("docs/MODELS.md is stale - regenerate with --docs:",
                  file=sys.stderr)
            for line in list(difflib.unified_diff(
                    got.splitlines(), want.splitlines(),
                    "committed", "generated", lineterm=""))[:40]:
                print(line, file=sys.stderr)
            rc = 1
        matrix_errors = check_selfcheck_matrix(root, manifests)
        for err in matrix_errors:
            print("error: " + err, file=sys.stderr)
        if matrix_errors:
            rc = 1
        return rc

    if args.diff_cmake:
        return diff_cmake(manifests, args.diff_cmake)

    return 0


if __name__ == "__main__":
    sys.exit(main())

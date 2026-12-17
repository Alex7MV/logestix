#!/usr/bin/env python3
"""Manifest verification-class schema, gate consistency and matrix rendering.

The verification class is not prose: it is a required manifest field whose
declared gates must agree with the class. These tests mutate live rows so a
validator that silently stops rejecting an inconsistent manifest fails here.
"""
import dataclasses
import json
import os
from pathlib import Path

import gen_model_manifest as g

ROOT = Path(__file__).resolve().parents[1]


def expect_error(manifests, needle):
    errs, _warn = g.validate(manifests, ROOT, partial=True)
    joined = "\n".join(errs)
    assert needle in joined, f"expected {needle!r} in errors, got:\n{joined}"
    return errs


def main() -> int:
    manifests = g.load_manifests(ROOT)
    assert manifests, "no manifests loaded"
    assert "generative_llm" in g.VERIFICATION_CLASSES
    assert "decision_scorer" in g.VERIFICATION_CLASSES
    assert "multimodal_vlm" in g.VERIFICATION_CLASSES
    assert "embedding_reranker" in g.VERIFICATION_CLASSES

    # Every live manifest declares a known class; exactly the decision model is
    # decision_scorer and every other row is generative_llm.
    counts = {name: 0 for name in g.VERIFICATION_CLASSES}
    for m in manifests:
        assert m.verification_class in g.VERIFICATION_CLASSES, m.model_type
        counts[m.verification_class] += 1
    decision = [m for m in manifests
                if m.verification_class == "decision_scorer"]
    assert [m.model_type for m in decision] == ["nemotron-3.5-decision-8b"]
    assert counts["decision_scorer"] == 1
    assert counts["generative_llm"] == len(manifests) - 1
    assert counts["multimodal_vlm"] == 0
    assert counts["embedding_reranker"] == 0

    # schema: required field and unknown value rejection, through the real
    # loader (temporary dot-file in models/ is exempt from the path rule).
    flint_path = ROOT / "models" / "RecursiveSI" / "flint.json"
    flint_doc = json.loads(flint_path.read_text())
    tmp = ROOT / "models" / f".test-verification-{os.getpid()}.json"
    try:
        doc = json.loads(json.dumps(flint_doc))
        doc.pop("verification_class", None)
        tmp.write_text(json.dumps(doc))
        try:
            g.load_one(tmp)
            raise AssertionError("missing verification_class was accepted")
        except g.ManifestError as exc:
            assert "verification_class" in str(exc), str(exc)

        doc = json.loads(json.dumps(flint_doc))
        doc["verification_class"] = "nonsense_class"
        tmp.write_text(json.dumps(doc))
        try:
            g.load_one(tmp)
            raise AssertionError("unknown verification_class was accepted")
        except g.ManifestError as exc:
            assert "unknown verification_class" in str(exc), str(exc)
    finally:
        tmp.unlink(missing_ok=True)

    flint = g.load_one(flint_path)
    assert flint.verification_class == "generative_llm"

    # generative_llm requires the five generative gates.
    missing_fsi = dataclasses.replace(
        flint,
        stages={k: list(v) for k, v in flint.stages.items() if k != "fsi"},
        golden_debt={k: v for k, v in flint.golden_debt.items() if k != "fsi"},
    )
    expect_error([missing_fsi],
                 "requires gate stage 'fsi'")

    # A generative row may not claim the decision gate.
    declares_dec = dataclasses.replace(
        flint,
        stages=dict(flint.stages, dec=["test_flint_moe_det_selfcheck"]),
    )
    expect_error([declares_dec],
                 "not valid for verification_class generative_llm")

    # The class must agree with the profile gates too: a generative row with a
    # `dec` measurement is inconsistent even if its stage list looks fine.
    phi4 = g.load_one(ROOT / "models" / "microsoft" / "phi-4.json")
    phi4_profiles = json.loads(json.dumps(phi4.profiles))
    phi4_profiles["nvfp4"]["gates"]["dec"] = {
        "result": "pass", "date": "2026-12-17"}
    bad_gate = dataclasses.replace(phi4, profiles=phi4_profiles)
    expect_error([bad_gate], "not declared by verification_class generative_llm")

    # decision_scorer requires dec and rejects the generative stages.
    nemotron = g.load_one(
        ROOT / "models" / "nvidia" / "NVIDIA-Nemotron-3.5-Decision-8B-BF16.json")
    assert nemotron.verification_class == "decision_scorer"
    no_dec = dataclasses.replace(
        nemotron,
        stages={k: list(v) for k, v in nemotron.stages.items() if k != "dec"},
    )
    expect_error([no_dec], "requires gate stage 'dec'")

    decision_with_fsi = dataclasses.replace(
        nemotron,
        stages=dict(nemotron.stages, fsi=["test_nemotron_dense_dec_selfcheck"]),
    )
    expect_error([decision_with_fsi],
                 "not valid for verification_class decision_scorer")

    # A manifest class must agree with the passport's kVerificationKind.
    class_mismatch = dataclasses.replace(
        flint, verification_class="decision_scorer")
    expect_error([class_mismatch],
                 "declares a kVerificationKind that differs")

    # Reserved future classes are accepted by the schema (architectural hook),
    # not rejected as unknown.
    reserved = dataclasses.replace(flint, verification_class="multimodal_vlm")
    errs, _warn = g.validate([reserved], ROOT, partial=True)
    assert not any("unknown verification_class" in e for e in errs), errs

    # Rendered summary: explicit class column and one row for every model.
    text = g.render_selfcheck_summary(manifests)
    assert "| model | verification_class |" in text, text[:400]
    assert f"{len(manifests)} models" in text
    assert "generative_llm" in text and "decision_scorer" in text
    for m in manifests:
        row = f"| {m.model_type} | {m.verification_class} |"
        assert row in text, f"missing row {row!r}"

    # --check / check_selfcheck_matrix: the committed document carries the
    # current generated block.
    assert g.check_selfcheck_matrix(ROOT, manifests) == []

    print("verification_class manifest checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

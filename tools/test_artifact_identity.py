#!/usr/bin/env python3
"""The store check must bind a built profile to its artifact.fb bytes and tree.

A manifest's gate verdicts are evidence about one artifact.  A re-conversion
that leaves the manifest untouched makes those verdicts describe bytes that no
longer exist, so `check_store_rows` has to compare the recorded SHA-256 and
byte length with the artifact.fb that is actually on disk, and the recorded
`tree_bytes` with the files actually present. A declared waiver is scoped to
the measured actual fingerprint: a new conversion re-opens the failure instead
of inheriting the old waiver.
"""
import dataclasses
import hashlib
import tempfile
from pathlib import Path

import gen_model_manifest as g


def row_for(root: Path, payload: bytes, **artifact_overrides):
    row = g.load_one(root / "models" / "RecursiveSI" / "flint.json")
    art = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    art.update(artifact_overrides)
    profiles = {
        "nvfp4": dict(row.profiles["nvfp4"], status="built", artifact=art)
    }
    return dataclasses.replace(
        row,
        vault_org="IdentityOrg",
        vault_dir="IdentityModel",
        profiles=profiles,
    )


def put(store: Path, payload: bytes) -> Path:
    d = store / "IdentityOrg" / "IdentityModel" / "nvfp4"
    d.mkdir(parents=True, exist_ok=True)
    (d / "artifact.fb").write_bytes(payload)
    return d


def tree_bytes(directory: Path) -> int:
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        store = Path(td)
        payload = b"artifact-v1\n"
        put(store, payload)
        row = row_for(root, payload)

        assert g.check_store_rows([row], store, None).fails == []

        # Same path, different bytes: the registry's digest is now stale.
        put(store, b"artifact-v2-longer\n")
        report = g.check_store_rows([row], store, None)
        assert len(report.fails) == 1, report.fails
        problem = report.fails[0]
        assert problem.kind == "artifact_identity", problem
        assert "artifact.fb" in problem.render(), problem.render()

        # A declared waiver keeps the contradiction visible and the verdict OK.
        waiver = g.DriftWaiver(problem.kind, problem.path, "legacy", "test")
        declared = {("IdentityOrg", "IdentityModel", "nvfp4")}
        verdict = g.apply_waivers(
            report, [waiver], declared_artifacts=declared, declared_sources=set()
        )
        assert verdict.ok, verdict
        assert len(verdict.waived) == 1, verdict

        # The waiver is fingerprint-scoped: a new re-conversion is not covered.
        put(store, b"artifact-v3-after-waiver\n")
        changed = g.check_store_rows([row], store, None)
        verdict = g.apply_waivers(
            changed, [waiver], declared_artifacts=declared, declared_sources=set()
        )
        assert not verdict.ok, verdict
        assert len(verdict.unwaived) == 1, verdict

        # Once the registry is refreshed to the actual bytes, the old waiver is
        # stale: keeping it must fail, which forces its removal.
        fixed = g.check_store_rows(
            [row_for(root, b"artifact-v3-after-waiver\n")], store, None
        )
        verdict = g.apply_waivers(
            fixed, [waiver], declared_artifacts=declared, declared_sources=set()
        )
        assert not verdict.ok, verdict
        assert len(verdict.stale) == 1, verdict

        # A wrong byte count is also a contradiction even when the digest was
        # updated; otherwise a stale size field would be invisible.
        wrong_size = g.check_store_rows(
            [row_for(root, b"artifact-v3-after-waiver\n", bytes=1)], store, None
        )
        assert len(wrong_size.fails) == 1, wrong_size.fails
        assert wrong_size.fails[0].kind == "artifact_identity"

        # The tree size is the other half of the identity record. A plane file
        # can change while artifact.fb stays byte-identical; that must not leave
        # a stale `tree_bytes` verdict behind.
        payload = b"artifact-v1\n"
        directory = put(store, payload)
        row = row_for(root, payload, tree_bytes=tree_bytes(directory))
        assert g.check_store_rows([row], store, None).fails == []

        (directory / "pinned").mkdir()
        (directory / "pinned" / "layer_0.arrow").write_bytes(b"plane-v2")
        changed_tree = g.check_store_rows([row], store, None)
        assert len(changed_tree.fails) == 1, changed_tree.fails
        tree_problem = changed_tree.fails[0]
        assert tree_problem.kind == "artifact_tree", tree_problem
        assert tree_problem.path.endswith(
            f"/{tree_bytes(directory)}"), tree_problem
        waiver = g.DriftWaiver(tree_problem.kind, tree_problem.path,
                               "tree drift", "test")
        verdict = g.apply_waivers(
            changed_tree, [waiver],
            declared_artifacts={("IdentityOrg", "IdentityModel", "nvfp4")},
            declared_sources=set())
        assert verdict.ok, verdict
        assert len(verdict.waived) == 1, verdict

        # The waiver is fingerprint-scoped like artifact_identity: a different
        # tree size does not inherit it.
        (directory / "pinned" / "layer_0.arrow").write_bytes(b"plane-v3-longer")
        changed_again = g.check_store_rows([row], store, None)
        verdict = g.apply_waivers(
            changed_again, [waiver],
            declared_artifacts={("IdentityOrg", "IdentityModel", "nvfp4")},
            declared_sources=set())
        assert not verdict.ok, verdict
        assert len(verdict.unwaived) == 1, verdict

        # Landing the measured tree size makes the old declaration stale, so
        # keeping it fails and forces its removal.
        fixed = g.check_store_rows(
            [row_for(root, payload, tree_bytes=tree_bytes(directory))],
            store, None)
        verdict = g.apply_waivers(
            fixed, [waiver],
            declared_artifacts={("IdentityOrg", "IdentityModel", "nvfp4")},
            declared_sources=set())
        assert not verdict.ok, verdict
        assert len(verdict.stale) == 1, verdict

    print("artifact identity checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
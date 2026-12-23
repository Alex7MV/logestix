"""Contract tests for the model-adaptation skills.

The skills are executable documentation: a stale registration step or a
contradictory ctest selector sends the next ingestion down a path the build no
longer supports.  These cases pin the invariants that are cheap to check and
expensive to rediscover:

* every skill has loadable frontmatter;
* model/factory/ctest registration is manifest-driven, not hand-edited;
* the parity gates share one driver and one wiring procedure;
* model-scoped test commands use the generated ``model-<id>`` label;
* architecture/toolkit guidance matches the machine-checked registries;
* no substantial paragraph is copy-pasted across skills;
* explicit repository paths named by a skill still exist.

Host-only, no CUDA, no model weights.  Run directly:

    python3 tools/test_skill_docs.py

or through ctest as ``test_skill_docs`` (label ``fast``).
"""
import re
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / ".opencode" / "skills"

GATE_SKILLS = (
    "fsi-selfcheck",
    "code-selfcheck",
    "det-selfcheck",
    "mcp-selfcheck",
    "tool-selfcheck",
)

# Paths that are deliberately absent: the text names them as deleted legacy.
HISTORICAL_PATHS = {
    "tests/test_tool_roundtrip.h",
}

# Removed documentation exports and other intentionally absent glob targets.
HISTORICAL_GLOBS = {
    "docs/NVIDIA_DOCS_*.md",
}

PATH_PREFIXES = (
    "tests/", "tools/", "libs/", "apps/", "docs/", "cmake/", "models/",
    ".opencode/",
)
PATH_SUFFIXES = (
    ".md", ".cpp", ".h", ".cu", ".cuh", ".py", ".cmake", ".json", ".inc",
    ".txt",
)


def skill_path(name):
    return SKILLS / name / "SKILL.md"


def skill_text(name):
    return skill_path(name).read_text()


def frontmatter(text):
    """Return the simple YAML frontmatter mapping, or None when absent."""
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end < 0:
        return None
    fields = {}
    for line in text[4:end].splitlines():
        match = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if match:
            fields[match.group(1)] = match.group(2).strip()
    return fields


def without_code(text):
    return re.sub(r"```.*?```", "", text, flags=re.S)


def substantial_paragraphs(text):
    """Normalised prose blocks of >=25 words, excluding code and frontmatter."""
    text = without_code(text)
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end >= 0:
            text = text[end + 5:]
    for block in re.split(r"\n\s*\n", text):
        norm = " ".join(block.split())
        if len(norm.split()) >= 25:
            yield norm


class SkillFrontmatterTest(unittest.TestCase):
    def test_every_skill_has_a_name_and_description(self):
        paths = sorted(SKILLS.glob("*/SKILL.md"))
        self.assertGreaterEqual(len(paths), 15)
        for path in paths:
            with self.subTest(skill=path.parent.name):
                fields = frontmatter(path.read_text())
                self.assertIsNotNone(fields, "missing YAML frontmatter")
                self.assertEqual(fields.get("name"), path.parent.name)
                self.assertTrue(
                    fields.get("description", "").startswith("Use when"),
                    "description must start with 'Use when' and carry triggers",
                )


class RegistrationContractTest(unittest.TestCase):
    def test_parity_gates_use_the_shared_driver_and_manifest(self):
        stale = (
            "Full wiring is three files",
            "Copy the family's vault-path-helper",
            "test_model_suite_guard.cpp::Suites()`: add",
            "add the name to the `LABELS inference` list",
        )
        for name in GATE_SKILLS:
            with self.subTest(skill=name):
                text = skill_text(name)
                self.assertIn("tests/test_parity_gate.cpp", text)
                self.assertIn("lsx_add_parity_gate", text)
                self.assertIn("target_overrides", text)
                for phrase in stale:
                    self.assertNotIn(phrase, text)
                self.assertNotRegex(
                    text,
                    r"Add `tests/test_<family>_(?:fsi|code|det|mcp|tool)_selfcheck\.cpp`",
                )

    def test_ingestion_uses_generated_registry_and_shared_selfcheck(self):
        text = skill_text("ingesting-a-model")
        self.assertIn("model_registry.inc", text)
        self.assertIn("test_selfcheck_driver.cpp", text)
        self.assertNotIn(
            "Register the string `kType` in `libs/lsxcommon/src/model_registry.cpp`",
            text,
        )
        self.assertNotIn("Add `tests/test_<model>_selfcheck.cpp`", text)
        self.assertNotIn("add_test(NAME test_perf_baseline_", text)

    def test_model_scoped_ctest_commands_use_the_generated_label(self):
        for name in (
            "ingesting-a-model",
            "test-lifecycle",
            "running-a-model",
            "perf-tuning-a-model",
        ):
            with self.subTest(skill=name):
                text = skill_text(name)
                self.assertNotRegex(text, r'-R\s+"<model_type>"')
                self.assertNotIn("one `-R` over", text)
                self.assertNotIn("all one `-R`", text)
                self.assertNotIn("`-R` on the model_type", text)
        for name in ("ingesting-a-model", "test-lifecycle", "running-a-model"):
            with self.subTest(skill=name, check="label-example"):
                self.assertIn('-L "^model-', skill_text(name))
        agents = (ROOT / "AGENTS.md").read_text()
        self.assertNotIn('-R "<model_type>"', agents)

    def test_naming_rules_defer_to_the_guard_instead_of_a_stale_copy(self):
        text = skill_text("ingesting-a-model")
        self.assertIn("SchemeRegex()", text)
        self.assertNotIn(
            "`family` ∈ {glm, qwen, gemma, kimi, deepseek}", text
        )

    def test_decision_models_use_the_dec_gate(self):
        ingest = skill_text("ingesting-a-model")
        self.assertIn("DECSelfCheck", ingest)
        self.assertIn("tools/dec_capture.py", ingest)
        lifecycle = skill_text("test-lifecycle")
        self.assertIn("DECSelfCheck", lifecycle)
        self.assertIn("KIND dec", lifecycle)


class PlatformContractTest(unittest.TestCase):
    def test_architecture_and_toolkit_guidance_matches_the_registries(self):
        for name in (
            "test-lifecycle",
            "building-the-project",
            "cuda-cmake-build-gotchas",
        ):
            with self.subTest(skill=name):
                text = skill_text(name)
                self.assertNotIn("Blackwell-only GPUs", text)
                self.assertNotIn(
                    "Hopper/Ada/Ampere are deliberately unsupported", text
                )
                self.assertNotIn("CUDA Toolkit ≥13.2", text)
                self.assertNotIn("pins the 13.2 floor", text)
        for name in ("building-the-project", "cuda-cmake-build-gotchas"):
            with self.subTest(skill=name, check="supported-set"):
                text = skill_text(name)
                self.assertIn("GA10x", text)
                self.assertIn("12.6", text)

    def test_nvfp4_docs_do_not_require_a_removed_mirror(self):
        norm = " ".join(skill_text("nvfp4-blackwell-conventions").split())
        self.assertIn("no offline mirror", norm)
        self.assertNotIn("updating the NVIDIA mirror", norm)
        self.assertNotIn("not the mirror + test", norm)

    def test_cuda_toolkit_guard_is_documented_as_fast_and_gpu_locked(self):
        text = skill_text("logestix-repo-map")
        line = next(
            line for line in text.splitlines()
            if "tests/test_cuda_toolkit_guard.cu" in line
        )
        self.assertIn("label `fast`", line)
        self.assertIn("RESOURCE_LOCK", line)


class DuplicationContractTest(unittest.TestCase):
    def test_no_substantial_paragraph_is_copied_across_skills(self):
        seen = defaultdict(set)
        for path in sorted(SKILLS.glob("*/SKILL.md")):
            for paragraph in substantial_paragraphs(path.read_text()):
                seen[paragraph].add(path.parent.name)
        duplicates = {
            paragraph: sorted(names)
            for paragraph, names in seen.items()
            if len(names) > 1
        }
        self.assertEqual(duplicates, {})

    def test_mcp_rollout_does_not_carry_stale_counts(self):
        text = skill_text("mcp-selfcheck")
        self.assertNotIn("It covers two", text)
        self.assertNotIn("two-row pilot", text)
        self.assertNotIn("Current state: 48 rows", text)


def expand_braces(ref):
    """Expand the simple ``{a,b}`` groups used in skill path lists."""
    match = re.search(r"\{([^{}]+)\}", ref)
    if not match:
        return [ref]
    out = []
    for part in match.group(1).split(","):
        out.extend(expand_braces(ref[:match.start()] + part + ref[match.end():]))
    return out


class ReferenceContractTest(unittest.TestCase):
    def test_explicit_repository_paths_exist(self):
        missing = []
        for path in sorted(SKILLS.glob("*/SKILL.md")):
            text = path.read_text()
            for match in re.finditer(r"`([^`\n]+)`", text):
                ref = match.group(1)
                if not ref.startswith(PATH_PREFIXES):
                    continue
                if not ref.endswith(PATH_SUFFIXES):
                    continue
                if any(ch in ref for ch in "<>$*?|") or " " in ref:
                    continue
                if "..." in ref or ref in HISTORICAL_PATHS:
                    continue
                for expanded in expand_braces(ref):
                    if not (ROOT / expanded).exists():
                        line = text[:match.start()].count("\n") + 1
                        missing.append(
                            f"{path.parent.name}:{line}: {expanded} (from {ref})"
                        )
        self.assertEqual(missing, [])

    def test_explicit_globs_match_at_least_one_file(self):
        missing = []
        for path in sorted(SKILLS.glob("*/SKILL.md")):
            text = path.read_text()
            for match in re.finditer(r"`([^`\n]+)`", text):
                ref = match.group(1)
                if not ref.startswith(PATH_PREFIXES) or "*" not in ref:
                    continue
                if any(ch in ref for ch in "<>$|") or " " in ref:
                    continue
                if ".*" in ref or ref in HISTORICAL_GLOBS:
                    continue
                for expanded in expand_braces(ref):
                    if not list(ROOT.glob(expanded)):
                        line = text[:match.start()].count("\n") + 1
                        missing.append(
                            f"{path.parent.name}:{line}: no match for {expanded}"
                        )
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

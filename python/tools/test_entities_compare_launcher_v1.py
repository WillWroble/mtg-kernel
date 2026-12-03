"""entities_compare_v1.sh: the active entities recipe comes from the pinned source, not from a marker or the
environment. The launcher's functions run in bash against a stub entities_init_v1."""
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "entities_compare_v1.sh"

# Writes the recipe's name as the "initial state", so the active source shows which recipe made it.
STUB = """#!/bin/sh
case "$1" in
  init) printf '%s' "$4" > "$2" ;;
  parity) echo "$5" > "$4.recipe" ;;
esac
"""


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(tempfile.mkdtemp())
        self.root = self.cwd / "compare"
        (self.root / "sources").mkdir(parents=True)
        stub = self.cwd / "target" / "release" / "entities_init_v1"
        stub.parent.mkdir(parents=True)
        stub.write_text(STUB)
        stub.chmod(0o755)
        original = self.root / "sources" / "entities-initial.bin"
        original.write_text("p2")
        (self.root / "sources.json").write_text(json.dumps({"net8": {}, "entities": {"e_learner": {"initial": {
            "path": str(original), "sha256": hashlib.sha256(b"p2").hexdigest()}}}}))

    def bash(self, commands: str) -> str:
        return subprocess.run(["bash", "-c", f'source "{SCRIPT}"; set +e; ROOT="{self.root}"; {commands}'],
                              cwd=self.cwd, check=True, capture_output=True, text=True).stdout

    def active(self) -> str:
        pin = json.loads((self.root / "sources.json").read_text())["entities"]["e_learner"]["initial"]
        return Path(pin["path"]).read_text()

    def train(self, marker: str) -> None:
        (self.root / "entities").mkdir()
        (self.root / "entities" / "block-01").write_text(marker)

    def test_switching_back_restores_the_requested_recipe(self):
        self.train("p2 lineage")
        self.bash("switch_entities_recipe p2-capped")
        self.assertEqual(self.active(), "p2-capped")
        self.train("capped lineage")
        self.bash("switch_entities_recipe p2")
        self.assertEqual(self.active(), "p2")
        self.train("second p2 lineage")
        self.bash("switch_entities_recipe p2-capped")
        self.assertEqual(self.active(), "p2-capped")
        # each transition archived its own lineage
        self.assertEqual((self.root / "before-p2-capped" / "entities" / "block-01").read_text(), "p2 lineage")
        self.assertEqual((self.root / "before-p2" / "entities" / "block-01").read_text(), "capped lineage")
        self.assertEqual((self.root / "before-p2-capped-2" / "entities" / "block-01").read_text(),
                         "second p2 lineage")

    def test_repeating_the_active_recipe_changes_nothing(self):
        self.bash("switch_entities_recipe p2-capped")
        self.train("capped lineage")
        self.bash("switch_entities_recipe p2-capped")
        self.assertEqual(self.active(), "p2-capped")
        self.assertEqual((self.root / "entities" / "block-01").read_text(), "capped lineage")
        self.assertFalse((self.root / "before-p2-capped-2").exists())

    def test_a_resume_without_the_variable_reads_the_capped_recipe(self):
        self.bash("switch_entities_recipe p2-capped")
        self.assertEqual(self.bash("active_entities_recipe").strip(), "p2-capped")

    def test_a_source_off_its_hash_is_refused(self):
        (self.root / "sources" / "entities-initial.bin").write_text("changed")
        result = subprocess.run(["bash", "-c", f'source "{SCRIPT}"; set +e; ROOT="{self.root}"; '
                                               'switch_entities_recipe p2-capped; echo "status $?"'],
                                cwd=self.cwd, capture_output=True, text=True)
        self.assertIn("status 1", result.stdout)
        self.assertIn("does not match its hash", result.stderr)


if __name__ == "__main__":
    unittest.main()


class EvaluatorSettingsTests(unittest.TestCase):
    """The evaluator's settings are refused before anything is built."""

    def refused(self, env: str) -> str:
        run = subprocess.run(["bash", "-c", f'source "{SCRIPT}"; {env} workflow "$(mktemp -d)" 100'],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        return run.stderr

    def test_a_temperature_needs_the_xgraph_server(self):
        self.assertIn("needs ENTITIES_NET=xgraph", self.refused("EVAL_AGAINST=20 XGRAPH_TEMPERATURE=0.5"))

    def test_an_evaluator_trains_no_single_arm(self):
        self.assertIn("leave ARMS unset", self.refused("EVAL_AGAINST=20 ARMS=entities"))


    def test_the_a48_baseline_needs_the_xgraph_gpu_comparison(self):
        self.assertIn("A48_BASELINE trains both arms", self.refused("A48_BASELINE=1"))
        self.assertIn("A48_BASELINE trains both arms",
                      self.refused("A48_BASELINE=1 GPU=1 ENTITIES_NET=xgraph MERGE=16"))

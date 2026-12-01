"""seat_trajectories: verify a panel before publishing its scores and retiring its full games."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import entities_compare_v1 as compare

LEARNER, OPPONENT = {"checkpoint": "e"}, {"checkpoint": "n"}
IDS = ["h2h-o0-a", "h2h-o1-b", "h2h-o2-c"]

# A stand-in for the collector: writes each episode of the config, padded like
# a full game, and a receipt pinning each file's SHA-256.
COLLECTOR = '''
import hashlib, json, sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_text())
out = Path(config["output_directory"]); out.mkdir(parents=True)
pins = []
for i, episode in enumerate(config["episodes"]):
    path = out / f"episode-{i:04d}.json"
    path.write_text(json.dumps({"episode": {"id": episode["id"], "learner_seat": 0, "opponent": config["opponent"]},
                                "terminal": {"terminal_reward": [1 - 2 * (i % 2), 2 * (i % 2) - 1]},
                                "steps": [0] * 1000}))
    pins.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
(out / "collection.json").write_text(json.dumps({"complete": True, "source": config["source"], "trajectories": pins}))
'''


def panel_config(panel, source, opponent, decks, output_directory, workers, learner_seat=None):
    return {"source": source, "opponent": opponent, "output_directory": output_directory,
            "episodes": [{"id": i} for i in IDS]}


class SeatTrajectoriesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()) / "eval-block-01"
        self.root.mkdir()
        self.collector = self.root / "collector.py"
        self.collector.write_text(COLLECTOR)
        binary = self.root / "collect"
        binary.write_text(f"#!/bin/sh\nexec {sys.executable} {self.collector} \"$@\"\n")
        binary.chmod(0o755)
        self.binary = binary
        patcher = mock.patch.object(compare.ndb, "panel_config", panel_config)
        patcher.start()
        self.addCleanup(patcher.stop)

    def seat(self):
        return compare.seat_trajectories(0, LEARNER, OPPONENT, [], self.root, 1, self.binary)

    def test_publishes_verified_scores_then_retires_the_games(self):
        games = self.seat()
        out = self.root / "seat-0"
        self.assertEqual(sorted(g["episode"]["id"] for g in games), IDS)
        self.assertEqual(set(games[0]), {"episode", "terminal"})
        self.assertFalse(list(out.glob("episode-*.json")))
        self.assertFalse((out / "collection.json").exists())
        self.assertTrue((out / "collection.retired.json").exists())
        scored = json.loads((out / "scored.json").read_text())
        self.assertEqual(scored["sha256"], compare.games_sha256(scored["games"]))
        self.assertIn("steps", json.loads((self.root.parent / "parity-game.json").read_text()))

    def test_a_resumed_evaluation_reproduces_the_scores(self):
        first = self.seat()
        with mock.patch.object(compare.subprocess, "run", side_effect=AssertionError("collected again")):
            self.assertEqual(self.seat(), first)

    def test_an_interrupted_retirement_finishes_on_resume(self):
        real_unlink, calls = Path.unlink, []

        def failing_unlink(path, missing_ok=False):
            calls.append(path)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real_unlink(path, missing_ok=missing_ok)

        with mock.patch.object(Path, "unlink", failing_unlink), self.assertRaises(KeyboardInterrupt):
            self.seat()
        out = self.root / "seat-0"
        self.assertFalse((out / "collection.json").exists())  # never an active receipt with a missing pin
        with mock.patch.object(compare.subprocess, "run", side_effect=AssertionError("collected again")):
            self.assertEqual(len(self.seat()), len(IDS))
        self.assertFalse(list(out.glob("episode-*.json")))

    def test_a_tampered_score_file_is_set_aside_and_collected_again(self):
        first = self.seat()
        scored = self.root / "seat-0" / "scored.json"
        document = json.loads(scored.read_text())
        document["games"][0]["terminal"]["terminal_reward"] = [-1, 1]
        scored.write_text(json.dumps(document))
        self.assertEqual(self.seat(), first)
        self.assertTrue((self.root / "seat-0.other-pair-0" / "scored.json").exists())

    def test_a_game_off_its_receipt_hash_is_set_aside_with_its_files(self):
        out = self.root / "seat-0"
        compare.subprocess.run([str(self.binary), self.write_config(out)], check=True)
        game = out / "episode-0000.json"
        game.write_text(json.dumps({k: v for k, v in json.loads(game.read_text()).items() if k != "steps"}))
        self.seat()
        aside = self.root / "seat-0.unverified-0"
        self.assertEqual(len(list(aside.glob("episode-*.json"))), len(IDS))
        self.assertTrue((aside / "collection.json").exists())

    def test_a_wrong_panel_keeps_its_original_files(self):
        out = self.root / "seat-0"
        compare.subprocess.run([str(self.binary), self.write_config(out, IDS[:2])], check=True)
        receipt = json.loads((out / "collection.json").read_text())
        with self.assertRaises(SystemExit):
            self.seat()
        self.assertTrue((out / "collection.json").exists())
        self.assertFalse((out / "scored.json").exists())
        for pin in receipt["trajectories"]:
            self.assertEqual(hashlib.sha256(Path(pin["path"]).read_bytes()).hexdigest(), pin["sha256"])

    def write_config(self, out, ids=IDS):
        path = self.root / "manual.config.json"
        config = panel_config("h2h", LEARNER, OPPONENT, [], str(out), 1)
        config["episodes"] = [{"id": i} for i in ids]
        path.write_text(json.dumps(config))
        return str(path)


class XGraphModeTests(unittest.TestCase):
    """--learner xgraph: the x-graph source for the entities arm, XMage combat in every game of both arms."""

    def configs(self, combat):
        decks = Path(compare.__file__).resolve().parents[2] / "data" / "runtime_decks_v1.json"
        return [compare.block_config({"id": arm}, {"id": "net8"}, 1, decks, 1, Path("/tmp/native"), 16,
                                     combat=combat) for arm in ("net8", "entities")]

    def test_every_episode_of_both_arms_plays_xmage_combat(self):
        for config in self.configs(compare.combat_decisions("xgraph")):
            episodes = [e for it in config["iterations"] for e in it["episodes"]]
            self.assertTrue(episodes)
            self.assertTrue(all(e["episode"]["combat_decisions"] == "xmage" for e in episodes))

    def test_the_default_comparison_keeps_its_configs(self):
        for config in self.configs(compare.combat_decisions("entities")):
            self.assertFalse(any("combat_decisions" in e["episode"] for it in config["iterations"] for e in it["episodes"]))

    def test_sources(self):
        self.assertEqual(compare.source_key("entities", "xgraph"), "xgraph")
        self.assertEqual(compare.source_key("net8", "xgraph"), "net8")
        self.assertEqual(compare.source_key("entities", "entities"), "entities")


if __name__ == "__main__":
    unittest.main()

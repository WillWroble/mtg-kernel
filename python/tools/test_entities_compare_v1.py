"""seat_trajectories: verify a panel before publishing its scores and retiring its full games."""
import functools
from collections import Counter
import hashlib
import http.server
import json
import shutil
import struct
import sys
import tempfile
import threading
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
                                "decisions": [{"actor": 0, "logits": [0, 0]}, {"actor": 1, "logits": [0]}] * 500}))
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
        self.assertEqual(set(games[0]), {"episode", "terminal", "entropy"})
        # The learner's two-way ties are uniform; the opponent never had a choice.
        k = len(compare.ENTROPY_TEMPERATURES)
        self.assertEqual(games[0]["entropy"], {"learner": [[500.0] * k, 500], "opponent": [[0.0] * k, 0]})
        self.assertFalse(list(out.glob("episode-*.json")))
        self.assertFalse((out / "collection.json").exists())
        self.assertTrue((out / "collection.retired.json").exists())
        scored = json.loads((out / "scored.json").read_text())
        self.assertEqual(scored["sha256"], compare.games_sha256(scored["games"]))
        self.assertIn("decisions", json.loads((self.root.parent / "parity-game.json").read_text()))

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

    def test_a_panel_in_an_earlier_format_is_set_aside_and_collected_again(self):
        first = self.seat()
        scored = self.root / "seat-0" / "scored.json"
        document = json.loads(scored.read_text())
        games = [{k: v for k, v in game.items() if k != "entropy"} for game in document["games"]]
        del document["format"]
        scored.write_text(json.dumps({**document, "games": games, "sha256": compare.games_sha256(games)}))
        self.assertEqual(self.seat(), first)
        self.assertTrue((self.root / "seat-0.other-pair-0" / "scored.json").exists())

    def test_a_game_off_its_receipt_hash_is_set_aside_with_its_files(self):
        out = self.root / "seat-0"
        compare.subprocess.run([str(self.binary), self.write_config(out)], check=True)
        game = out / "episode-0000.json"
        game.write_text(json.dumps({k: v for k, v in json.loads(game.read_text()).items() if k != "decisions"}))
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
    """--learner xgraph: the x-graph source for the entities arm; each seat is
    asked combat in its net's style, XMage for the x-graph net, legacy for
    net-8 and its family (the fixed opponent)."""

    def configs(self, xgraph_entities):
        decks = Path(compare.__file__).resolve().parents[2] / "data" / "runtime_decks_v1.json"
        return {arm: compare.block_config({"id": arm}, {"id": "a48"}, 1, decks, 1, Path("/tmp/native"), 16,
                                          xgraph=xgraph_entities and arm == "entities", fixed_id="a48",
                                          previous={"id": "previous"})
                for arm in ("net8", "entities")}

    def episodes(self, config):
        return [e["episode"] for it in config["iterations"] for e in it["episodes"]]

    def test_net8_is_always_asked_legacy_combat(self):
        for xgraph in (True, False):
            self.assertFalse(any("combat_decisions" in e for e in self.episodes(self.configs(xgraph)["net8"])))

    def test_entities_seats_are_xmage_and_the_fixed_opponent_legacy(self):
        config = self.configs(True)["entities"]
        entries = [e for it in config["iterations"] for e in it["episodes"]]
        fixed = [e["episode"] for e in entries if e["opponent"] == {"kind": "fixed", "id": "a48"}]
        others = [e["episode"] for e in entries if e["opponent"] != {"kind": "fixed", "id": "a48"}]
        self.assertTrue(fixed and others)
        for e in fixed:
            want = ["legacy", "legacy"]
            want[e["learner_seat"]] = "xmage"
            self.assertEqual(e["combat_decisions"], want)
        self.assertTrue(all(e["combat_decisions"] == "xmage" for e in others))

    def test_the_default_comparison_keeps_its_configs(self):
        for config in self.configs(False).values():
            self.assertFalse(any("combat_decisions" in e for e in self.episodes(config)))

    def test_seat_combat(self):
        self.assertIsNone(compare.seat_combat((False, False), 0))
        self.assertEqual(compare.seat_combat((True, True), 1), "xmage")
        self.assertEqual(compare.seat_combat((True, False), 1), ["legacy", "xmage"])
        self.assertEqual(compare.seat_combat((False, True), 1), ["xmage", "legacy"])

    def test_sources(self):
        self.assertEqual(compare.source_key("entities", "xgraph"), "xgraph")
        self.assertEqual(compare.source_key("net8", "xgraph"), "net8")
        self.assertEqual(compare.source_key("entities", "entities"), "entities")


class OpponentTests(unittest.TestCase):
    """--fixed-source and --previous-block-opponent: which net each game's opponent is."""

    def config(self, **kwargs):
        decks = Path(compare.__file__).resolve().parents[2] / "data" / "runtime_decks_v1.json"
        return compare.block_config({"id": "learner"}, {"id": "a48"}, 1, decks, 1, Path("/tmp/native"), 162,
                                    **kwargs)

    def kinds(self, config):
        return Counter(str(e["opponent"]) for it in config["iterations"] for e in it["episodes"])

    def test_the_default_keeps_the_baseline_mix(self):
        config = self.config()
        self.assertEqual(config["opponents"], [{"id": compare.FIXED_ID, "source": {"id": "a48"}}])
        self.assertEqual(self.kinds(config), Counter({"{'kind': 'current'}": 486, "{'kind': 'initial'}": 810,
                                                      f"{{'kind': 'fixed', 'id': '{compare.FIXED_ID}'}}": 324}))

    def test_the_previous_block_plays_the_block_start_games(self):
        config = self.config(fixed_id="a48", previous={"id": "previous"})
        self.assertEqual(len(config["iterations"]), 1)
        self.assertEqual(config["opponents"], [{"id": "a48", "source": {"id": "a48"}},
                                               {"id": compare.PREVIOUS_ID, "source": {"id": "previous"}}])
        self.assertEqual(self.kinds(config), Counter({"{'kind': 'current'}": 486,
                                                      f"{{'kind': 'fixed', 'id': '{compare.PREVIOUS_ID}'}}": 810,
                                                      "{'kind': 'fixed', 'id': 'a48'}": 324}))

    def test_each_block_plays_the_one_before_its_start(self):
        """Blocks 1 and 2 play the fresh net as their previous block, block 3 block 1's final checkpoint."""
        seen = []
        root = Path(tempfile.mkdtemp())

        def block_config(source, fixed, block, *args):
            seen.append((block, source.get("checkpoint"), args[-1]))
            return {"block": block}

        def resumed(command):
            native = root / "entities" / f"block-{len(seen):02d}"
            native.mkdir(parents=True)
            (native / "completion.json").write_text("{}")
            return True

        sources = {"entities": {"id": "fresh"}, "a48": {"id": "a48"}}
        (root / "sources.json").write_text(json.dumps(sources))
        with mock.patch.object(compare, "block_config", block_config), \
                mock.patch.object(compare, "resumed", resumed), \
                mock.patch.object(compare, "prune_block", lambda native: None), \
                mock.patch.object(compare, "final_checkpoint", lambda native: native.name):
            compare.main(["run", "--sources", str(root / "sources.json"), "--arm", "entities", "--blocks", "3",
                          "--root", str(root), "--workers", "1", "--binary", "/bin/true", "--fixed-source", "a48",
                          "--previous-block-opponent"])
        self.assertEqual(seen, [(1, None, {"id": "fresh"}), (2, "block-01", {"id": "fresh"}),
                                (3, "block-02", {"id": "fresh", "checkpoint": "block-01"})])


class FixedGamesTests(unittest.TestCase):
    """record_fixed_games: the block's fixed-opponent games' win rate, from its game files before pruning."""

    def block(self, kinds_and_rewards):
        native = Path(tempfile.mkdtemp()) / "block-03"
        collect = native / "iterations" / "000000" / "attempt-000000" / "collect"
        collect.mkdir(parents=True)
        episodes, pins = [], []
        for k, (opponent, reward) in enumerate(kinds_and_rewards):
            episodes.append({"episode": {"id": f"e{k}"}, "opponent": opponent})
            path = collect / f"episode-{k:04d}.json"
            seat = k % 2
            path.write_text(json.dumps({"episode": {"id": f"e{k}", "learner_seat": seat},
                                        "terminal": {"terminal_reward": [reward, -reward][::1 if seat == 0 else -1]}}))
            pins.append({"path": str(path)})
        (collect / "collection.json").write_text(json.dumps({"trajectories": pins}))
        native.with_suffix(".config.json").write_text(json.dumps({"iterations": [{"episodes": episodes}]}))
        return native

    def test_counts_only_the_fixed_opponents_games(self):
        a48, other = {"kind": "fixed", "id": "a48"}, {"kind": "current"}
        native = self.block([(a48, 1), (a48, -1), (a48, 1), (other, -1), (other, -1), (a48, 0)])
        out = native.parent / "block-03.a48.json"
        compare.record_fixed_games(native, out, "a48")
        self.assertEqual(json.loads(out.read_text())["fixed_games"], compare.win_rate([1.0, 0.0, 1.0, 0.5]))

    def test_a_pruned_block_has_nothing_to_record(self):
        native = self.block([({"kind": "fixed", "id": "a48"}, 1)])
        shutil.rmtree(native / "iterations/000000/attempt-000000/collect")
        out = native.parent / "block-03.a48.json"
        compare.record_fixed_games(native, out, "a48")
        self.assertFalse(out.exists())

    def test_a_missing_fixed_game_is_refused(self):
        native = self.block([({"kind": "fixed", "id": "a48"}, 1)])
        (native / "iterations/000000/attempt-000000/collect/collection.json").write_text('{"trajectories": []}')
        with self.assertRaises(SystemExit):
            compare.record_fixed_games(native, native.parent / "x.json", "a48")


class MirrorTests(unittest.TestCase):
    """A served comparison ROOT's sources and final checkpoints, copied to the same path."""

    def test_copies_the_sources_and_each_final_checkpoint_only(self):
        served, root = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()) / "compare"
        (served / "sources" / "net8").mkdir(parents=True)
        (served / "sources.json").write_text("{}")
        (served / "sources" / "net8" / "parameters.f32le").write_bytes(b"\0" * 8)
        for arm, block in (("entities", 20), ("entities", 40), ("net8", 20), ("net8", 40)):
            update = served / arm / f"block-{block}" / "iterations" / "000010" / "update"
            update.mkdir(parents=True)
            (update / "checkpoint.json").write_text(arm)
            (update / "update.json").write_text("{}")
            pin = {"update": {"path": str(root / update.relative_to(served) / "update.json")}}
            (update.parent / "complete.json").write_text(json.dumps(pin))
            completion = {"iterations": [{"path": str(root / update.parent.relative_to(served) / "complete.json")}]}
            (update.parent.parent.parent / "completion.json").write_text(json.dumps(completion))
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=served)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        handler.log_message = lambda *args: None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        compare.main(["mirror", "--url", f"http://127.0.0.1:{server.server_port}", "--root", str(root),
                      "--blocks", "20", "40", "--opponent-blocks", "20"])
        copied = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
        expected = ["sources.json", "sources/net8/parameters.f32le"] + [
            f"{arm}/block-{block}/{name}" for arm, block in (("entities", 20), ("entities", 40), ("net8", 20))
            for name in ("completion.json", "iterations/000010/complete.json",
                         "iterations/000010/update/checkpoint.json", "iterations/000010/update/update.json")]
        self.assertEqual(copied, sorted(expected))
        self.assertEqual((root / "net8/block-20/iterations/000010/update/checkpoint.json").read_text(), "net8")
        # A block regenerated since replaces the earlier copy.
        (served / "entities/block-40/iterations/000010/update/checkpoint.json").write_text("regenerated")
        compare.main(["mirror", "--url", f"http://127.0.0.1:{server.server_port}", "--root", str(root),
                      "--blocks", "40", "--opponent-blocks", "20"])
        self.assertEqual((root / "entities/block-40/iterations/000010/update/checkpoint.json").read_text(), "regenerated")


class EntropyTests(unittest.TestCase):
    def test_near_greedy_logits_do_not_underflow(self):
        bits = lambda *v: list(struct.unpack(f"{len(v)}I", struct.pack(f"{len(v)}f", *v)))
        trajectory = {"episode": {"learner_seat": 0},
                      "decisions": [{"actor": 0, "logits": bits(1000, -1000, 0)}, {"actor": 1, "logits": bits(0, 0)}]}
        k = len(compare.ENTROPY_TEMPERATURES)
        self.assertEqual(compare.entropy_sums(trajectory), {"learner": [[0.0] * k, 1], "opponent": [[1.0] * k, 1]})

    def test_a_lower_temperature_sharpens_the_policy(self):
        z = (2.0, 1.0, 0.0)
        entropies = [compare.normalized_entropy(z, t) for t in compare.ENTROPY_TEMPERATURES]
        self.assertEqual(entropies, sorted(entropies))
        self.assertLess(entropies[0], 1e-6)


if __name__ == "__main__":
    unittest.main()

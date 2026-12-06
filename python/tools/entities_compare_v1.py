"""Entities net vs net-8: one arm of the architecture comparison (v1).

Both arms train fresh, on the nine-deck baseline's schedule and frozen method
(``nine_deck_baseline_v1``: every ordered deck pair, 10 games per update,
opponents current / block-start / fixed, gamma 1, lambda 0.9, lr 1e-4, value
coefficient 0.5, entropy 0), under the same run label, so both arms play the
same seeds. Only the learner differs: the fresh net-8 or the fresh entities
net on the same FlatV4 shell (``entities_init_v1 sources``). Updates are
serial in both arms (preparation workers 1): the entities update reads its
saved rows without replaying them and uses every core for its gradient. The fixed
opponent is that fresh net-8 in both arms (the baseline's A48 is not
available here).

Each block is one ``native_expanded_training_run_v1`` run: block 1 starts
from the arm's fresh source, block b from block b-1's final checkpoint. A
rerun resumes: finished blocks are skipped, and the native driver resumes a
partial block from its completed iterations.

CLI:
  run --sources SOURCES.json --arm net8|entities --blocks N --root DIR
      --workers W --binary PATH [--max-new-iterations K] [--merge M]
      [--learning-rate LR] [--preparation-workers P]
      [--max-batch-mebibytes MIB] [--max-prepared-mebibytes MIB] [--driver-arg ARG]...
      [--learner entities|xgraph] [--fixed-source KEY] [--previous-block-opponent]
  (``--fixed-source``: the sources entry of the fixed opponent, net8 by
  default (e.g. a48, made by ``rebind_card_db_v1``); with
  ``--previous-block-opponent`` the baseline's block-start games play the
  previous block's final checkpoint instead, for a lineage whose block is one
  update, whose block start is the current net; ``--record-fixed-games``
  writes each block's win rate in its games against the fixed opponent to
  ARM/block-NN.KEY.json before its games are pruned.)
  (``--learner xgraph``: the entities arm is the x-graph learner, MageZero's
  entity net on XMage graphs, source ``xgraph`` of ``entities_init_v1
  xsources``, and every seat the x-graph net plays is asked combat in
  XMage's style, every seat net-8 or its family (A48, g115, Basilisk 1)
  plays in the legacy style it reads (``seat_combat``); give it to both
  arms and to ``eval``.)
  (``--merge`` makes every M consecutive updates of a block one update of
  10*M games; ``--learning-rate`` replaces the baseline's; the preparation
  workers, trajectory bound and prepared tensor bound go to the native
  config as given;
  ``--driver-arg`` is passed to the native driver, e.g. its GPU flags.)
  (``--max-new-iterations`` is passed to the native driver and stops after
  the first unfinished block: a bounded check of the configs.)
  eval --sources SOURCES.json --blocks N --root DIR --workers W --binary PATH
      The entities arm's block-N checkpoint against the net-8 arm's on the
      baseline's panel (``panel_cases``: every ordered deck pair, 12 dev
      seeds, both seats; 1,944 games; with --opponent-blocks K, net-8's
      block K instead, in ROOT/eval-eN-nK; with --opponent-arm entities, the
      entities arm's block K, in ROOT/eval-eN-eK), collected by
      ``expanded_deck_training_v1`` (PATH). Writes the entities win rate
      overall and per deck with 95% intervals to --out, atomically, only for
      the complete panel; a draw counts half, with each net's mean
      normalized policy entropy over its decisions with a choice
      (``policy_entropy``: 0 always one action, 1 uniform; ``policy_entropy_at``:
      the same with both nets' logits divided by each of
      ENTROPY_TEMPERATURES, from the same decisions). --arm net8 and
      --opponent-source KEY evaluate the net-8 arm's block N, or with either
      arm, against a sources entry (e.g. a48), in ROOT/eval-ARM-NN-KEY. --tag TAG
      suffixes the evaluation's directory, for a pairing played otherwise
      than its checkpoints say (e.g. at another temperature).
  mirror --url URL --root DIR --blocks N... --opponent-blocks K...
      Copies from URL, serving another comparison's ROOT, what evaluating
      the entities blocks N against net-8's blocks K reads: the sources and
      those blocks' final checkpoints, at the same paths under DIR (they pin
      absolute paths, so DIR must be the same path). Every file is copied
      again, so a block regenerated since an earlier copy is never stale.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import nine_deck_baseline_v1 as ndb

RUN = "r1"
FIXED_ID = "fresh-net8"
PREVIOUS_ID = "previous-block"


def source_key(arm: str, learner: str) -> str:
    """The sources entry of ``arm``: the x-graph learner's for the entities arm under ``--learner xgraph``."""
    return "xgraph" if arm == "entities" and learner == "xgraph" else arm


def seat_combat(xgraph: tuple[bool, bool], learner_seat: int) -> str | list[str] | None:
    """An episode's ``combat_decisions``: each seat asked combat in the style
    its net reads, XMage for the x-graph net, legacy for net-8 and its
    family. ``xgraph``: whether the (learner, opponent) is the x-graph net.
    None (no field) when both seats are legacy, one name when both agree,
    else the pair by seat."""
    modes = ["legacy", "legacy"]
    for seat, plays in ((learner_seat, xgraph[0]), (1 - learner_seat, xgraph[1])):
        if plays:
            modes[seat] = "xmage"
    return None if modes == ["legacy"] * 2 else modes[0] if modes[0] == modes[1] else modes


def set_combat(episodes: list[dict], learner_xgraph: bool, opponent_xgraph: list[bool]) -> None:
    """``opponent_xgraph``: per episode, whether the x-graph net plays its other seat."""
    for episode, opponent in zip(episodes, opponent_xgraph, strict=True):
        if learner_xgraph or opponent:
            combat = seat_combat((learner_xgraph, opponent), episode["learner_seat"])
            if combat is not None:
                episode["combat_decisions"] = combat


def merge_iterations(config: dict, merge: int) -> None:
    """Makes every ``merge`` consecutive iterations of ``config`` one, in
    order (the last may be shorter)."""
    narrow = config["iterations"]
    config["iterations"] = [{"episodes": [e for it in narrow[k:k + merge] for e in it["episodes"]]}
                            for k in range(0, len(narrow), merge)]


def block_config(source: dict, fixed: dict, block: int, decks_path: Path, workers: int, native: Path,
                 merge: int = 1, learning_rate: float | None = None, preparation_workers: int = 1,
                 max_batch_mebibytes: int | None = None, max_prepared_mebibytes: int | None = None,
                 xgraph: bool = False, fixed_id: str = FIXED_ID, previous: dict | None = None) -> dict:
    """``previous``: the source the baseline's block-start (``initial``) games
    play instead, as a second fixed opponent (PREVIOUS_ID). ``xgraph``: the
    learner is the x-graph net, as is every opponent but the fixed one
    (net-8's family), for each seat's combat style."""
    config = ndb.block_config({
        "run": RUN, "block": block, "runtime_decks": str(decks_path), "initial_source": source,
        "fixed_opponent": fixed, "update_backend": {"kind": "cpu"}, "collection_workers": workers,
        "preparation_workers": preparation_workers, "output_directory": str(native)})
    merge_iterations(config, merge)
    if learning_rate is not None:
        config["learning_rate"] = learning_rate
    if max_batch_mebibytes is not None:
        config["max_trajectory_batch_mebibytes"] = max_batch_mebibytes
    if max_prepared_mebibytes is not None:
        config["max_prepared_tensor_mebibytes"] = max_prepared_mebibytes
    config["opponents"][0]["id"] = fixed_id
    if previous is not None:
        config["opponents"].append({"id": PREVIOUS_ID, "source": previous})
    for iteration in config["iterations"]:
        for episode in iteration["episodes"]:
            kind = episode["opponent"].get("kind")
            if kind == "fixed":
                episode["opponent"]["id"] = fixed_id
            elif kind == "initial" and previous is not None:
                episode["opponent"] = {"kind": "fixed", "id": PREVIOUS_ID}
        entries = iteration["episodes"]
        set_combat([entry["episode"] for entry in entries], xgraph,
                   [xgraph and entry["opponent"] != {"kind": "fixed", "id": fixed_id} for entry in entries])
    return config


def final_checkpoint(native: Path) -> dict:
    """The pinned checkpoint of a finished block's last update."""
    completion = json.loads((native / "completion.json").read_text(encoding="utf-8"))
    last = json.loads(Path(completion["iterations"][-1]["path"]).read_text(encoding="utf-8"))
    update = json.loads(Path(last["update"]["path"]).read_text(encoding="utf-8"))
    return update["checkpoint"]


def record_fixed_games(native: Path, out: Path, fixed_id: str) -> None:
    """Writes a finished block's games against its fixed opponent (the
    schedule's fixed-kind games: 324 of a block's 1,620) as ``out``, once,
    before ``prune_block`` deletes the games: the learner's win rate with its
    95% interval, a draw counting half. For a lineage of one update per block
    these games are all played by the block's starting checkpoint (the
    previous block's final one); otherwise by every checkpoint along the
    block. A block already pruned (no game left) has nothing to record."""
    receipts = sorted(native.glob("iterations/*/attempt-*/collect/collection.json"))
    if out.exists() or not receipts:
        return
    config = json.loads(native.with_suffix(".config.json").read_text(encoding="utf-8"))
    ids = {e["episode"]["id"] for it in config["iterations"] for e in it["episodes"]
           if e["opponent"] == {"kind": "fixed", "id": fixed_id}}
    scores = []
    for receipt in receipts:
        for pin in json.loads(receipt.read_text(encoding="utf-8"))["trajectories"]:
            trajectory = json.loads(Path(pin["path"]).read_bytes())
            episode = trajectory["episode"]
            if episode["id"] in ids:
                reward = trajectory["terminal"]["terminal_reward"][episode["learner_seat"]]
                scores.append(1.0 if reward > 0 else 0.0 if reward < 0 else 0.5)
    if len(scores) != len(ids):
        raise SystemExit(f"{native}: {len(scores)} games against {fixed_id}, not the schedule's {len(ids)}")
    publish(out, {"opponent": fixed_id, "fixed_games": win_rate(scores)})


def prune_block(native: Path) -> None:
    """Deletes a finished block's bulk (about 100 MB per iteration): every
    game file, and every update's outputs but its receipt, except the last
    update's (the next block's start and the evaluation's checkpoint). The
    run's and iterations' receipts stay. Idempotent."""
    completion = json.loads((native / "completion.json").read_text(encoding="utf-8"))
    last = json.loads(Path(completion["iterations"][-1]["path"]).read_text(encoding="utf-8"))
    keep = Path(last["update"]["path"]).parent
    for collect in native.glob("iterations/*/attempt-*/collect"):
        shutil.rmtree(collect)
    for update in native.glob("iterations/*/attempt-*/update"):
        if update != keep:
            for item in update.iterdir():
                if item.name != "update.json":
                    shutil.rmtree(item) if item.is_dir() else item.unlink()


def set_aside(path: Path, reason: str) -> None:
    """Renames ``path`` to the first free ``path.<reason>-<k>``, keeping it."""
    k = 0
    while path.with_name(f"{path.name}.{reason}-{k}").exists():
        k += 1
    path.rename(path.with_name(f"{path.name}.{reason}-{k}"))


REFUSED_RESUME = "resume plan or implementation differs"


def resumed(command: list[str]) -> bool:
    """Runs the native driver, passing its stderr through. False if it
    refused to resume (its plan binds the build's commit, tree and config);
    any other failure raises."""
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as process:
        refused = False
        for line in process.stderr:
            sys.stderr.write(line)
            refused = refused or REFUSED_RESUME in line
    if process.returncode and refused:
        return False
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return True


def restart(arm: str, block: int, path: Path, native: Path, reason: str) -> None:
    """Sets an unfinished block's config and run aside, so it starts over."""
    print(json.dumps({"arm": arm, "block": block, "restart": reason}), flush=True)
    set_aside(path, "stale")
    if native.exists():
        set_aside(native, "stale")


def run(args: argparse.Namespace) -> None:
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    fresh, fixed = sources[source_key(args.arm, args.learner)], sources[args.fixed_source]
    fixed_id = FIXED_ID if args.fixed_source == "net8" else args.fixed_source
    root = args.root.resolve() / args.arm
    root.mkdir(parents=True, exist_ok=True)
    decks = Path(__file__).resolve().parents[2] / "data" / "runtime_decks_v1.json"
    source = previous = fresh
    for block in range(1, args.blocks + 1):
        native = root / f"block-{block:02d}"
        if not (native / "completion.json").exists():
            path = root / f"block-{block:02d}.config.json"
            # An unfinished block this run cannot resume restarts from its
            # starting checkpoint with a fresh config: one other than this
            # invocation's recipe would write (workers, bounds, merge, learning
            # rate, source), or one the driver refuses to resume (started by a
            # build of another commit or tree).
            config = block_config(source, fixed, block, decks, args.workers, native, args.merge,
                                  args.learning_rate, args.preparation_workers, args.max_batch_mebibytes,
                                  args.max_prepared_mebibytes, args.arm == "entities" and args.learner == "xgraph",
                                  fixed_id,
                                  previous if args.previous_block_opponent else None)
            old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if old is not None and old != config:
                restart(args.arm, block, path, native, "changed config")
            limit = [] if args.max_new_iterations is None else ["--max-new-iterations", str(args.max_new_iterations)]
            for attempt in range(2):
                if not path.exists():
                    path.write_text(json.dumps(config, separators=(",", ":")) + "\n", encoding="utf-8")
                print(json.dumps({"arm": args.arm, "block": block, "config": str(path)}), flush=True)
                if resumed([str(args.binary), str(path), *args.driver_arg, *limit]):
                    break
                if attempt:
                    raise SystemExit(f"block {block}: the driver refused a fresh run")
                restart(args.arm, block, path, native, "refused resume")
            if limit:
                return
        if args.record_fixed_games:
            record_fixed_games(native, root / f"block-{block:02d}.{fixed_id}.json", fixed_id)
        prune_block(native)
        previous, source = source, {**fresh, "checkpoint": final_checkpoint(native)}
        print(json.dumps({"arm": args.arm, "block": block, "final_checkpoint": source["checkpoint"]}), flush=True)


def arm_source(sources: dict, arm: str, root: Path, blocks: int, learner: str = "entities") -> dict:
    return {**sources[source_key(arm, learner)], "checkpoint": final_checkpoint(root.resolve() / arm / f"block-{blocks:02d}")}


def win_rate(scores: list[float]) -> dict:
    n = len(scores)
    p = sum(scores) / n
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    return {"games": n, "win_rate": round(p, 4), "ci95": [round(p - half, 4), round(p + half, 4)]}


def seat_trajectories(seat: int, learner: dict, opponent: dict, decks: list, root: Path, workers: int,
                      binary: Path, xgraph: tuple[bool, bool] = (False, False)) -> list[dict]:
    """One seat's panel games, collected unless a complete collection of
    exactly its panel, by this learner against this opponent, exists. An
    interrupted collection, one of another checkpoint pair, or one whose
    games no longer match their receipt's hashes is set aside and the seat
    collected again; anything else fails rather than score a partial or
    mixed panel. A verified panel is published as ``scored.json`` (each
    game's episode and terminal, with their own hash) before its full games
    and receipt are retired: a full game is megabytes and a panel has 1,944."""
    out = root / f"seat-{seat}"
    config = ndb.panel_config("h2h", learner, opponent, decks, str(out), workers, learner_seat=seat)
    set_combat(config["episodes"], xgraph[0], [xgraph[1]] * len(config["episodes"]))
    expected = sorted(episode["id"] for episode in config["episodes"])
    scored_path, receipt_path = out / "scored.json", out / "collection.json"
    if scored_path.exists():
        games = scored_games(scored_path, learner, opponent, expected)
        if games is not None:
            retire(out)
            return games
        set_aside(out, "other-pair")
    elif out.exists() and not receipt_path.exists():
        set_aside(out, "incomplete")
    elif out.exists() and not verified(receipt_path):
        set_aside(out, "unverified")
    elif out.exists() and not same_pair(out, learner, opponent):
        set_aside(out, "other-pair")
    if not out.exists():
        path = root / f"seat-{seat}.config.json"
        path.write_text(json.dumps(config, separators=(",", ":")) + "\n", encoding="utf-8")
        subprocess.run([str(binary), str(path)], check=True)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    pins = receipt["trajectories"]
    games = []  # one full game in memory at a time
    for pin in pins:
        data = Path(pin["path"]).read_bytes()
        trajectory = json.loads(data)
        if hashlib.sha256(data).hexdigest() != pin["sha256"] or trajectory["episode"].get("opponent") != opponent:
            raise SystemExit(f"seat {seat}: {pin['path']} does not match its receipt or this opponent")
        games.append({**{k: trajectory[k] for k in SCORED_KEYS}, "entropy": entropy_sums(trajectory)})
        del data, trajectory
    ids = sorted(game["episode"]["id"] for game in games)
    if receipt.get("complete") is not True or ids != expected or receipt.get("source") != learner:
        raise SystemExit(f"seat {seat}: the collection is not exactly its {len(expected)}-case panel")
    # One full game stays, for the launcher's PyTorch/Rust parity check.
    keep = root.parent / "parity-game.json"
    if seat == 0 and not keep.exists():
        partial = keep.with_name(keep.name + ".partial")
        shutil.copyfile(pins[0]["path"], partial)
        os.replace(partial, keep)
    publish(scored_path, {"format": SCORED_FORMAT, "source": learner, "opponent": opponent, "games": games,
                          "sha256": games_sha256(games)})
    retire(out)
    return games


def retire(out: Path) -> None:
    """Retires a published seat's full collection: the receipt is renamed
    first, so no active receipt pins a missing file, then its games are
    deleted. Idempotent, so an interrupted retirement finishes on resume."""
    active, retired = out / "collection.json", out / "collection.retired.json"
    if active.exists():
        active.rename(retired)
    if retired.exists():
        for pin in json.loads(retired.read_text(encoding="utf-8"))["trajectories"]:
            Path(pin["path"]).unlink(missing_ok=True)


SCORED_KEYS = ("episode", "terminal")
# The version of a published panel's per-game record (``scored.json``): a
# panel of another version is set aside and collected again, since its full
# games are already retired. 2: each game's entropy at ENTROPY_TEMPERATURES.
SCORED_FORMAT = 2


# Temperatures, relative to the one played, at which each decision's entropy
# is also recorded: the entropy-matching temperature is read off one panel.
ENTROPY_TEMPERATURES = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


def normalized_entropy(z: tuple, t: float) -> float:
    """The normalized entropy of softmax(z / t), in log-sum-exp form so that
    no probability is formed and none underflows."""
    top = max(z)
    w = [math.exp((v - top) / t) for v in z]
    total = sum(w)
    return (math.log(total) - sum(x * (v - top) / t for x, v in zip(w, z)) / total) / math.log(len(z))


def entropy_sums(trajectory: dict) -> dict:
    """Per side (learner or opponent): the sums of its normalized policy
    entropies at each of ENTROPY_TEMPERATURES and the count of its decisions
    with a choice; logits are binary32 bits."""
    sums = {side: [[0.0] * len(ENTROPY_TEMPERATURES), 0] for side in ("learner", "opponent")}
    for decision in trajectory["decisions"]:
        n = len(decision["logits"])
        if n < 2:
            continue
        z = struct.unpack(f"{n}f", struct.pack(f"{n}I", *decision["logits"]))
        side = sums["learner" if decision["actor"] == trajectory["episode"]["learner_seat"] else "opponent"]
        side[0] = [total + normalized_entropy(z, t) for total, t in zip(side[0], ENTROPY_TEMPERATURES)]
        side[1] += 1
    return sums


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def games_sha256(games: list[dict]) -> str:
    return hashlib.sha256(json.dumps(games, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def publish(path: Path, document: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(partial, path)


def verified(receipt_path: Path) -> bool:
    """Whether every game the receipt pins exists with its pinned hash."""
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    return all(Path(pin["path"]).is_file() and sha256_file(Path(pin["path"])) == pin["sha256"]
               for pin in receipt["trajectories"])


def scored_games(path: Path, learner: dict, opponent: dict, expected: list[str]) -> list[dict] | None:
    """A published panel's games if it is exactly this pair's panel, in
    SCORED_FORMAT, and matches its own hash, else None."""
    scored = json.loads(path.read_text(encoding="utf-8"))
    games = scored["games"]
    if (scored.get("format") != SCORED_FORMAT or scored.get("sha256") != games_sha256(games)
            or scored.get("source") != learner
            or scored.get("opponent") != opponent
            or any(game["episode"].get("opponent") != opponent for game in games)
            or sorted(game["episode"]["id"] for game in games) != expected):
        return None
    return games


def same_pair(out: Path, learner: dict, opponent: dict) -> bool:
    """Whether a complete collection was played by ``learner`` against
    ``opponent``: its receipt's source and every game's opponent."""
    receipt = json.loads((out / "collection.json").read_text(encoding="utf-8"))
    if receipt.get("source") != learner:
        return False
    return all(json.loads(Path(pin["path"]).read_text(encoding="utf-8"))["episode"].get("opponent") == opponent
               for pin in receipt["trajectories"])


def evaluate(args: argparse.Namespace) -> None:
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    against = args.blocks if args.opponent_blocks is None else args.opponent_blocks
    if args.blocks < 1 or against < 1:
        raise SystemExit(f"checkpoint blocks must be positive, not {args.blocks} and {against}")
    learner = arm_source(sources, args.arm, args.root, args.blocks, args.learner)
    if args.opponent_source is not None:
        opponent, against_name = sources[args.opponent_source], args.opponent_source
        name = f"eval-{args.arm}-{args.blocks:02d}-{args.opponent_source}"
    elif args.arm != "entities":
        raise SystemExit("an arm other than entities is evaluated against --opponent-source only")
    else:
        opponent, against_name = arm_source(sources, args.opponent_arm, args.root, against, args.learner), args.opponent_arm
        # Any other pairing than a milestone's gets its own directory.
        tag = "n" if args.opponent_arm == "net8" else "e"
        milestone = against == args.blocks and args.opponent_arm == "net8"
        name = f"eval-block-{args.blocks:02d}" if milestone else f"eval-e{args.blocks:02d}-{tag}{against:02d}"
    root = args.root.resolve() / (f"{name}-{args.tag}" if args.tag else name)
    root.mkdir(parents=True, exist_ok=True)
    decks = ndb.load_decks(Path(__file__).resolve().parents[2] / "data" / "runtime_decks_v1.json")
    scores, by_deck = [], {}
    entropy = {side: [[0.0] * len(ENTROPY_TEMPERATURES), 0] for side in ("learner", "opponent")}
    for seat in (0, 1):  # a collection held at most 1,024 episodes when panels were split by seat
        for trajectory in seat_trajectories(seat, learner, opponent, decks, root, args.workers, args.binary,
                                            (args.arm == "entities" and args.learner == "xgraph",
                                             args.opponent_source is None and args.opponent_arm == "entities"
                                             and args.learner == "xgraph")):
            terminal, episode = trajectory["terminal"], trajectory["episode"]
            reward = terminal["terminal_reward"][episode["learner_seat"]]
            score = 1.0 if reward > 0 else 0.0 if reward < 0 else 0.5
            scores.append(score)
            for side, (totals, count) in trajectory["entropy"].items():
                entropy[side][0] = [a + b for a, b in zip(entropy[side][0], totals)]
                entropy[side][1] += count
            deck = ndb.DECK_NAMES[int(episode["id"].split("-o")[1].split("-")[0])]
            by_deck.setdefault(deck, []).append(score)
    expected = len(ndb.panel_cases())
    if len(scores) != expected:
        raise SystemExit(f"the panel has {len(scores)} games, not {expected}")
    report = {f"{args.arm}_vs_{against_name}": win_rate(scores),
              f"by_{args.arm}_deck": {deck: win_rate(s) for deck, s in sorted(by_deck.items())}}
    if all(count for _, count in entropy.values()):
        # By role: in entities self-play both sides are the entities arm.
        at = {str(t): {side: round(totals[i] / count, 4) for side, (totals, count) in entropy.items()}
              for i, t in enumerate(ENTROPY_TEMPERATURES)}
        report["policy_entropy"] = at["1.0"]
        report["policy_entropy_at"] = at
    partial = args.out.with_name(args.out.name + ".partial")
    partial.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    os.replace(partial, args.out)
    print(json.dumps(report, indent=1))


def mirror(args: argparse.Namespace) -> None:
    root = args.root.resolve()

    def get(path: Path, suffix: str = ""):
        # RunPod's proxy refuses Python's default user agent.
        url = f"{args.url}/{path.relative_to(root)}{suffix}"
        return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mtg-kernel-mirror"}),
                                      timeout=600)

    def fetch(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with get(path) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        os.replace(partial, path)
        return path

    def fetch_tree(path: Path) -> None:
        with get(path, "/") as response:
            listing = response.read().decode()
        for name in re.findall(r'href="([^"?]+)"', listing):
            (fetch_tree if name.endswith("/") else fetch)(path / name.rstrip("/"))

    fetch(root / "sources.json")
    fetch_tree(root / "sources")
    for arm, blocks in (("entities", args.blocks), ("net8", args.opponent_blocks)):
        for block in blocks:
            completion = json.loads(fetch(root / arm / f"block-{block:02d}" / "completion.json").read_text(encoding="utf-8"))
            iteration = json.loads(fetch(Path(completion["iterations"][-1]["path"])).read_text(encoding="utf-8"))
            fetch_tree(Path(iteration["update"]["path"]).parent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="op", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--sources", type=Path, required=True)
    run_parser.add_argument("--arm", choices=("net8", "entities"), required=True)
    run_parser.add_argument("--blocks", type=int, required=True)
    run_parser.add_argument("--root", type=Path, required=True)
    run_parser.add_argument("--workers", type=int, required=True)
    run_parser.add_argument("--binary", type=Path, required=True)
    run_parser.add_argument("--max-new-iterations", type=int)
    run_parser.add_argument("--merge", type=int, default=1)
    run_parser.add_argument("--learning-rate", type=float)
    run_parser.add_argument("--preparation-workers", type=int, default=1)
    run_parser.add_argument("--max-batch-mebibytes", type=int)
    run_parser.add_argument("--max-prepared-mebibytes", type=int)
    run_parser.add_argument("--driver-arg", action="append", default=[])
    run_parser.add_argument("--learner", choices=("entities", "xgraph"), default="entities")
    run_parser.add_argument("--fixed-source", default="net8", help="the sources entry of the fixed opponent")
    run_parser.add_argument("--previous-block-opponent", action="store_true",
                            help="the block-start games play the previous block's final checkpoint")
    run_parser.add_argument("--record-fixed-games", action="store_true",
                            help="before pruning, record each block's win rate in its fixed-opponent games")
    eval_parser = sub.add_parser("eval")
    eval_parser.add_argument("--sources", type=Path, required=True)
    eval_parser.add_argument("--blocks", type=int, required=True)
    eval_parser.add_argument("--root", type=Path, required=True)
    eval_parser.add_argument("--workers", type=int, required=True)
    eval_parser.add_argument("--binary", type=Path, required=True)
    eval_parser.add_argument("--out", type=Path, required=True)
    eval_parser.add_argument("--opponent-blocks", type=int,
                             help="the opponent's block (default: the entities block)")
    eval_parser.add_argument("--opponent-arm", choices=("net8", "entities"), default="net8",
                             help="the opponent's arm (entities: an earlier entities checkpoint)")
    eval_parser.add_argument("--arm", choices=("net8", "entities"), default="entities",
                             help="the arm whose block-N checkpoint is evaluated")
    eval_parser.add_argument("--opponent-source", help="a sources entry to play instead (e.g. a48)")
    eval_parser.add_argument("--learner", choices=("entities", "xgraph"), default="entities")
    eval_parser.add_argument("--tag", help="a suffix of the evaluation's directory")
    mirror_parser = sub.add_parser("mirror")
    mirror_parser.add_argument("--url", required=True)
    mirror_parser.add_argument("--root", type=Path, required=True)
    mirror_parser.add_argument("--blocks", type=int, nargs="+", required=True)
    mirror_parser.add_argument("--opponent-blocks", type=int, nargs="*", default=[],
                               help="net-8's blocks (none: an evaluation against earlier entities blocks)")
    args = parser.parse_args(argv)
    {"run": run, "eval": evaluate, "mirror": mirror}[args.op](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

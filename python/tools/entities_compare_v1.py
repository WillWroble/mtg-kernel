"""Entities net vs net-8: one arm of the architecture comparison (v1).

Both arms train fresh, on the nine-deck baseline's schedule and frozen method
(``nine_deck_baseline_v1``: every ordered deck pair, 10 games per update,
opponents current / block-start / fixed, gamma 1, lambda 0.9, lr 1e-4, value
coefficient 0.5, entropy 0), under the same run label, so both arms play the
same seeds. Only the learner differs: the fresh net-8 or the fresh entities
net on the same FlatV4 shell (``entities_init_v1 sources``). The fixed
opponent is that fresh net-8 in both arms (the baseline's A48 is not
available here).

Each block is one ``native_expanded_training_run_v1`` run: block 1 starts
from the arm's fresh source, block b from block b-1's final checkpoint. A
rerun resumes: finished blocks are skipped, and the native driver resumes a
partial block from its completed iterations.

CLI:
  run --sources SOURCES.json --arm net8|entities --blocks N --root DIR
      --workers W --binary PATH [--max-new-iterations K]
  (``--max-new-iterations`` is passed to the native driver and stops after
  the first unfinished block: a bounded check of the configs.)
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import nine_deck_baseline_v1 as ndb

RUN = "r1"
FIXED_ID = "fresh-net8"


def block_config(source: dict, fixed: dict, block: int, decks_path: Path, workers: int, native: Path) -> dict:
    config = ndb.block_config({
        "run": RUN, "block": block, "runtime_decks": str(decks_path), "initial_source": source,
        "fixed_opponent": fixed, "update_backend": {"kind": "cpu"}, "collection_workers": workers,
        "preparation_workers": workers, "output_directory": str(native)})
    config["opponents"][0]["id"] = FIXED_ID
    for iteration in config["iterations"]:
        for episode in iteration["episodes"]:
            if episode["opponent"].get("kind") == "fixed":
                episode["opponent"]["id"] = FIXED_ID
    return config


def final_checkpoint(native: Path) -> dict:
    """The pinned checkpoint of a finished block's last update."""
    completion = json.loads((native / "completion.json").read_text(encoding="utf-8"))
    last = json.loads(Path(completion["iterations"][-1]["path"]).read_text(encoding="utf-8"))
    update = json.loads(Path(last["update"]["path"]).read_text(encoding="utf-8"))
    return update["checkpoint"]


def run(args: argparse.Namespace) -> None:
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    fresh, fixed = sources[args.arm], sources["net8"]
    root = args.root.resolve() / args.arm
    root.mkdir(parents=True, exist_ok=True)
    decks = Path(__file__).resolve().parents[2] / "data" / "runtime_decks_v1.json"
    source = fresh
    for block in range(1, args.blocks + 1):
        native = root / f"block-{block:02d}"
        if not (native / "completion.json").exists():
            path = root / f"block-{block:02d}.config.json"
            if not path.exists():
                config = block_config(source, fixed, block, decks, args.workers, native)
                path.write_text(json.dumps(config, separators=(",", ":")) + "\n", encoding="utf-8")
            print(json.dumps({"arm": args.arm, "block": block, "config": str(path)}), flush=True)
            limit = [] if args.max_new_iterations is None else ["--max-new-iterations", str(args.max_new_iterations)]
            subprocess.run([str(args.binary), str(path), *limit], check=True)
            if limit:
                return
        source = {**fresh, "checkpoint": final_checkpoint(native)}
        print(json.dumps({"arm": args.arm, "block": block, "final_checkpoint": source["checkpoint"]}), flush=True)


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
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

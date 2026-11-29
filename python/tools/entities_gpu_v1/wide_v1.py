"""A wide variant of the comparison's block config, for GPU throughput runs:
every ``merge`` consecutive updates of the nine-deck block (10 games each)
become one update of ``10 * merge`` games, collected by ``workers`` threads
at once, so remote scoring batches up to that many decisions. A wide
update's trajectory bound is raised with it (8 MiB per game, at most the
driver's 4096 MiB).

    python wide_v1.py --sources SOURCES.json --block B --merge K
        --workers W --updates U --out CONFIG.json --output-directory DIR

``--updates`` keeps the first U wide updates (all by default). Prints the
config's path. The entities arm only: the native driver raises net-8's bound
only for prepared updates, which this comparison does not use.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import entities_compare_v1 as compare  # noqa: E402

MAX_BATCH_MEBIBYTES = 4096  # the native driver's ceiling


def wide_config(source: dict, fixed: dict, block: int, merge: int, workers: int, native: Path,
                updates: int | None = None) -> dict:
    decks = Path(compare.__file__).resolve().parents[2] / "data" / "runtime_decks_v1.json"
    config = compare.block_config(source, fixed, block, decks, workers, native)
    narrow = config["iterations"]
    config["iterations"] = [{"episodes": [e for it in narrow[k:k + merge] for e in it["episodes"]]}
                            for k in range(0, len(narrow), merge)][:updates]
    if merge > 1:
        # An entities game's trajectory is a few MB; the default bound
        # (512 MiB) holds about 100 games.
        config["max_trajectory_batch_mebibytes"] = min(MAX_BATCH_MEBIBYTES, max(512, 8 * 10 * merge))
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--merge", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    config = wide_config(sources["entities"], sources["net8"], args.block, args.merge, args.workers,
                         args.output_directory.resolve(), args.updates)
    args.out.write_text(json.dumps(config, separators=(",", ":")) + "\n", encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

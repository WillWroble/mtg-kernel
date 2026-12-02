"""The kernel's MageZero preprocessing (``xmage_graph_v1::prepare_v1``) against
MageZero's own: each decision of an ``xmage_graph_samples_v1`` prepared-jsonl
dump (its raw graph and the kernel's preprocessed form) is run through the GPU
server's ``entity_net.prepare`` (``dataset.node_types``,
``H5Graphs.hide_opponent_hand``, ``flatten_zones(mode="entities")``), in
batches as the server forms them and each state alone, and every array must be
equal: ids, values, node types, edges in order, labels and candidates.

    MAGEZERO_SRC=.../src/magezero python3 scripts/xmage_graph_prepare_parity_v1.py DUMP.jsonl [--batch 160]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "tools" / "entity_net_gpu_v1"))
import entity_net as mz  # noqa: E402
from bench_server import unbatch  # noqa: E402

KEYS = ("ids", "values", "node_type", "edge_child", "edge_parent", "edge_label", "candidates")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dump")
    parser.add_argument("--batch", type=int, default=160)
    args = parser.parse_args()
    records = [json.loads(line) for line in open(args.dump)]
    raw = [r["raw"] for r in records]
    batched = [s for lo in range(0, len(raw), args.batch) for s in unbatch(mz.prepare(raw[lo:lo + args.batch]))]
    mismatches = 0
    for k, (r, ours) in enumerate(zip(records, batched)):
        alone = unbatch(mz.prepare([r["raw"]]))[0]
        for key in KEYS:
            kernel = np.asarray(r["prepared"][key], np.int64)
            for name, theirs in (("batched", ours[key]), ("alone", alone[key])):
                if not np.array_equal(kernel, np.asarray(theirs, np.int64)):
                    mismatches += 1
                    if mismatches <= 10:
                        print(f"decision {k}: {key} differs from MageZero's ({name})")
    nodes = sum(len(r["raw"]["ids"]) for r in records)
    kept = sum(len(r["prepared"]["ids"]) for r in records)
    print(json.dumps({"decisions": len(records), "raw_nodes": nodes, "prepared_nodes": kept,
                      "decision_types": {str(t): sum(r["decision_type"] == t for r in records)
                                         for t in sorted({r["decision_type"] for r in records})},
                      "mismatched_arrays": mismatches}))
    return 1 if mismatches or not records else 0


if __name__ == "__main__":
    raise SystemExit(main())

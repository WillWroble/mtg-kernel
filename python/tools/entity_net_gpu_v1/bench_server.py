"""Where the GPU server's scoring time goes, by stage, on real kernel graphs
(docs/xmage-graph-samples/json): MageZero's preprocessing (hide the
opponent's hand, entity flattening), vocab mapping and batching, NetGraph's
plan, the forward, and reading the candidates' logits. Both request paths:
"raw" states preprocessed on the server, and "prepared" states, preprocessed
by the kernel, whose "prepare" stage is only concatenation.

    MAGEZERO_SRC=.../src/magezero python bench_server.py [--device cuda] [--batches 1,16,64,160]

Prints one JSON line per batch size and path: milliseconds per batch for each stage.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

import entity_net as mz


def unbatch(d) -> list[dict]:
    """A prepared batch split back into prepared states (with ``node_type``), as the kernel sends them."""
    states = []
    for k in range(d.N):
        n, e, c = (slice(o[k], o[k + 1]) for o in (d.offsets, d.edge_offsets, d.cand_offsets))
        states.append({"ids": d.ids[n], "values": d.values[n], "node_type": d.node_type[n],
                       "edge_child": d.edge_child[e], "edge_parent": d.edge_parent[e], "edge_label": d.edge_label[e],
                       "candidates": d.cand_node[c]})
    return states


def load_states() -> list[dict]:
    root = Path(__file__).resolve().parents[3] / "docs" / "xmage-graph-samples" / "json"
    states = []
    for path in sorted(glob.glob(str(root / "*.json"))):
        d = json.loads(Path(path).read_text())
        states.append({"ids": d["indices"], "values": d["values"], "edge_child": d["edge_child"],
                       "edge_parent": d["edge_parent"], "edge_label": d["edge_label"],
                       "candidates": d["policy_node"], "decision_type": d["action_type"]})
    return states


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batches", default="1,16,64,160")
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    samples = load_states()
    # as the kernel sends them
    prepared = [{**p, "decision_type": s["decision_type"]} for p, s in zip(unbatch(mz.prepare(samples)), samples)]
    net = mz.MageZeroNet(args.device)
    # a vocab as after a few updates: every id in the samples has a row
    d0 = mz.prepare(samples)
    net.grow(np.unique(d0.ids[d0.node_type == mz.NodeType.LEAF]).tolist(), np.unique(d0.edge_label).tolist())
    net.net.eval()
    cuda = args.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    rng = np.random.default_rng(0)
    for size, (path, pool) in ((int(b), p) for b in args.batches.split(",")
                               for p in (("raw", samples), ("prepared", prepared))):
        stages = dict.fromkeys(("prepare", "map_and_batch", "plan", "forward", "logits"), 0.0)
        for rep in range(args.reps + 1):
            states = [pool[i] for i in rng.integers(0, len(pool), size)]
            t0 = time.perf_counter()
            d = mz.batch(states)
            t1 = time.perf_counter()
            node_row, edge_row = mz.mz_dataset.map_ids(d.ids, d.node_type, d.edge_label, net.vocab, net.edge_vocab)
            t = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.int64))
            st = mz.mz_dataset.states_of(d.edge_offsets)
            g = mz.mz_model.Graphs(t(d.node_type), t(node_row), t(d.values), t(d.offsets),
                                   t(d.edge_child + d.offsets[st]), t(d.edge_parent + d.offsets[st]),
                                   t(edge_row)).to(args.device)
            sync()
            t2 = time.perf_counter()
            with torch.no_grad():
                plan = net.net.plan(g)
                sync()
                t3 = time.perf_counter()
                out = net.net(g, plan)[:4]
                sync()
                t4 = time.perf_counter()
                logits, _ = net.logits(d, [s["decision_type"] for s in states], out)
                logits.cpu()
            t5 = time.perf_counter()
            if rep:  # the first is warm-up
                for k, v in zip(stages, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                    stages[k] += v
        ms = {k: round(1e3 * v / args.reps, 2) for k, v in stages.items()}
        total = sum(ms.values())
        print(json.dumps({"device": args.device, "path": path, "batch": size, "ms_per_batch": ms, "total_ms": round(total, 2),
                          "states_per_s": round(1e3 * size / total), "nodes_per_state": round(len(d.ids) / size)}),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Scoring throughput of the PyTorch entities net by batch size, on real
graphs (a parity fixture, ``entities_init_v1 parity``): the host-side packing
(``plan``) and the device forward, timed apart.

    python bench.py FIXTURE_DIR [--device cuda] [--batches 1,10,...] [--reps 20]

Prints one JSON line per batch size: milliseconds per batch for plan and
forward, and graphs per second for both together.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import Config, EntitiesNet, plan


def timed(fn, device: str, reps: int) -> float:
    """Mean seconds per call over ``reps`` calls, after one warm-up."""
    fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batches", default="1,10,32,100,256,512,1024")
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    fixture = json.loads((args.fixture / "parity.json").read_text(encoding="utf-8"))
    values = torch.from_numpy(np.fromfile(args.fixture / "values.bin", dtype="<f4"))
    net = EntitiesNet(Config(**fixture["config"]), values).to(args.device)
    graphs = [{k: np.asarray(v) for k, v in g.items()} for g in fixture["graphs"]]
    rng = np.random.default_rng(0)
    for batch in (int(b) for b in args.batches.split(",")):
        sample = [graphs[i] for i in rng.integers(0, len(graphs), batch)]
        packing = timed(lambda: plan(sample, net.c, args.device), args.device, args.reps)
        p = plan(sample, net.c, args.device)
        with torch.no_grad():
            forward = timed(lambda: net(p), args.device, args.reps)
        print(json.dumps({"device": args.device, "batch": batch, "plan_ms": round(1e3 * packing, 3),
                          "forward_ms": round(1e3 * forward, 3),
                          "graphs_per_s": round(batch / (packing + forward))}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

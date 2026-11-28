"""Checks the PyTorch entities net against the Rust one on a parity fixture
(``entities_init_v1 parity TRAJECTORY OUT ROWS``): the same parameters score
the same graphs, all in one batch, to float tolerance.

    python parity_check.py FIXTURE_DIR [--device cuda]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import Config, EntitiesNet, plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    fixture = json.loads((args.fixture / "parity.json").read_text(encoding="utf-8"))
    values = torch.from_numpy(np.fromfile(args.fixture / "values.bin", dtype="<f4"))
    net = EntitiesNet(Config(**fixture["config"]), values).to(args.device)
    with torch.no_grad():
        logits, value = net(plan(fixture["graphs"], net.c, args.device))
        logits, value = logits.cpu(), value.cpu()
        # A batch of one must agree with the batch.
        single_logits, single_value = net(plan(fixture["graphs"][:1], net.c, args.device))
    p = plan(fixture["graphs"], net.c, "cpu")
    worst = 0.0
    for k, expected in enumerate(fixture["outputs"]):
        lo, hi = p.ranges[k]
        got = torch.cat([logits[lo:hi], value[k:k + 1]])
        want = torch.tensor(expected["logits"] + [expected["value"]])
        worst = max(worst, float(((got - want).abs() / (want.abs() + 1e-3)).max()))
    lo, hi = p.ranges[0]
    batch_gap = float((single_logits.cpu() - logits[lo:hi]).abs().max())
    print(json.dumps({"graphs": len(fixture["graphs"]), "worst_relative_error": worst,
                      "batch_of_one_gap": batch_gap}))
    return 0 if worst < 1e-3 and batch_gap < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())

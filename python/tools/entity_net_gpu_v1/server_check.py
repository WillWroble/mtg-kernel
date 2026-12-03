"""The MageZero server end to end over its Unix socket, on hand-built
XMage-shaped states (``magezero_check.sample``): a fresh net is written and
loaded, scored, trained for a few steps (the vocab grows past MageZero's
threshold and Adam follows, its history kept), and the trained container
reloads to the same scores.

    MAGEZERO_SRC=.../src/magezero python server_check.py [--device cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

import entity_net as mz
import gpu_server as server
from bench_server import load_states, unbatch
from magezero_check import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_wire_v1 import recv_exact  # noqa: E402


def request(path: str, header: dict, arrays: dict | None = None) -> dict:
    arrays = arrays or {}
    header = {**header, "arrays": [[k, v.dtype.str, len(v)] for k, v in arrays.items()]}
    body = json.dumps(header).encode()
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect(path)
        conn.sendall(struct.pack("<I", len(body)) + body + b"".join(v.tobytes() for v in arrays.values()))
        reply = json.loads(recv_exact(conn, struct.unpack("<I", recv_exact(conn, 4))[0]))
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def prepared(states: list[dict]) -> list[dict]:
    """The states through MageZero's preprocessing, as the kernel sends them."""
    return [{**p, "decision_type": s["decision_type"]} for p, s in zip(unbatch(mz.prepare(states)), states)]


def packed(states: list[dict]) -> dict:
    cat = lambda k: np.concatenate([np.asarray(s[k], "<i4") for s in states])
    offsets = lambda k: np.concatenate([[0], np.cumsum([len(s[k]) for s in states])]).astype("<i8")
    return {"ids": cat("ids"), "values": cat("values"), "edge_child": cat("edge_child"),
            "edge_parent": cat("edge_parent"), "edge_label": cat("edge_label"), "candidates": cat("candidates"),
            "node_offsets": offsets("ids"), "edge_offsets": offsets("edge_child"),
            "candidate_offsets": offsets("candidates"),
            "decision_types": np.array([s["decision_type"] for s in states], "<i4"),
            **({"node_type": np.concatenate([np.asarray(s["node_type"], "i1") for s in states])}
               if mz.is_prepared(states) else {})}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="mz"))
    path = str(tmp / "s")
    threading.Thread(target=server.serve, args=(path, args.device, 256), daemon=True).start()
    while not Path(path).exists():
        time.sleep(0.05)

    state = fresh = request(path, {"op": "init", "seed": 1, "out": str(tmp / "c0")})["state"]
    raw = (tmp / "c0").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == state
    assert not request(path, {"op": "held", "state": state})["held"]
    request(path, {"op": "load", "state": state}, {"container": np.frombuffer(raw, np.uint8)})
    states = [sample(k) for k in (mz.PRIORITY, mz.CHOOSE_TARGET, mz.CHOOSE_USE)]
    first = request(path, {"op": "score_batch", "state": state}, packed(states))
    assert len(first["logits"]) == 7 and len(first["values"]) == 3
    print("fresh net: scores", [round(x, 4) for x in first["logits"]])

    rows = [{"selected": 1, "advantage": 1.0, "value_target": 1.0, "first": 1.0},
            {"selected": 0, "advantage": 1.0, "value_target": 1.0, "first": 1.0},
            {"selected": 1, "advantage": 1.0, "value_target": 1.0, "first": 1.0}]
    for step in range(5):  # 15 states: past the vocab threshold in the fourth step
        out = str(tmp / f"c{step + 1}")
        reply = request(path, {"op": "train", "state": state, "out": out, "lr": 1e-3, "value_coefficient": 0.5,
                               "batch": 3, "rows": rows}, packed(states))
        assert np.isfinite(reply["loss"]) and reply["state"] != state
        state = reply["state"]
    print(f"trained 5 steps: loss {reply['loss']:.4f}, leaf rows {reply['leaf_rows']}, edge rows {reply['edge_rows']}")
    assert reply["leaf_rows"] > 1 and reply["edge_rows"] > 0
    after = request(path, {"op": "score_batch", "state": state}, packed(states))
    # the advantage-weighted choices became more likely
    probability = lambda logits, lo, hi, k: float(torch.softmax(torch.tensor(logits[lo:hi]), 0)[k])
    for lo, hi, k in ((0, 2, 1), (2, 5, 0), (5, 7, 1)):
        assert probability(after["logits"], lo, hi, k) > probability(first["logits"], lo, hi, k)
    print("the rewarded choices gained probability:",
          [round(probability(after["logits"], lo, hi, k), 3) for lo, hi, k in ((0, 2, 1), (2, 5, 0), (5, 7, 1))])

    # the last container reloads to the same scores in a fresh model
    raw = Path(out).read_bytes()
    other = server.Model(args.device)
    other.load(state, raw)
    with torch.no_grad():
        again = server.score_batch(other, {"state": state}, packed(states), 256)
    assert np.allclose(again["logits"], after["logits"], atol=1e-5)
    print("the trained container reloads to the same scores")

    # Growing a table keeps Adam's history: the fourth step grows the leaf
    # table, whose step count then goes on from the first three.
    model = server.Model(args.device)
    model.load(fresh, (tmp / "c0").read_bytes())
    state = fresh
    for step in range(4):
        reply = server.train(model, {"state": state, "out": str(tmp / f"g{step}"), "lr": 1e-3,
                                     "value_coefficient": 0.5, "batch": 3, "rows": rows}, packed(states))
        state = reply["state"]
    held = model.get(state)
    assert reply["leaf_rows"] > 1 and int(held.opt.state[held.net.net.embedding.weight]["step"]) == held.step == 4
    print("a grown table keeps its Adam step count")

    # Preprocessed states (the kernel's path) score and train as the same states raw.
    real = states + load_states()
    raw_scores = server.score_batch(model, {"state": state}, packed(real), 256)
    prep_scores = server.score_batch(model, {"state": state}, packed(prepared(real)), 256)
    assert all(np.allclose(prep_scores[k], raw_scores[k], atol=1e-5) for k in raw_scores)  # CUDA sums vary in the last bit
    real_rows = [{"selected": 0, "advantage": 1.0, "value_target": 1.0, "first": 1.0} for _ in real]
    trained = []
    for arrays in (packed(real), packed(prepared(real))):
        model.load(fresh, (tmp / "c0").read_bytes())
        torch.manual_seed(0)  # the same leaf dropout
        trained.append(server.train(model, {"state": fresh, "out": str(tmp / "p"), "lr": 1e-3,
                                            "value_coefficient": 0.5, "batch": len(real), "rows": real_rows}, arrays))
    # The same batch reaches the net, so the same loss to the GPU sums' own run-to-run noise. (The stepped
    # weights are not compared: that noise can flip a tiny gradient's sign, which Adam turns into a full step.)
    a, b = mz.batch(real), mz.batch(prepared(real))
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in vars(a))
    assert all(np.isclose(trained[0][k], trained[1][k], atol=1e-5) for k in trained[0]
               if isinstance(trained[0][k], float)), trained
    print(f"preprocessed states score and train as raw ones ({len(real)} states, loss {trained[0]['loss']:.4f})")

    # The node cache scores as the full forward: cold, repeated, and with one leaf changed per state (only its
    # node and those below it recompute).
    changed = [{**s, "values": np.where(np.arange(len(s["values"])) == np.flatnonzero(np.asarray(s["values"]))[0],
                                        np.asarray(s["values"]) + 3, s["values"])} for s in states]
    cache = mz.mz_cache.NodeCache(held.net.net, args.device, 4096)
    with torch.no_grad():
        held.net.net.eval()
        for batch in (states, states, changed, states + changed):
            (a, _, va), (b, _, vb) = server.outputs(held.net, batch), server.outputs(held.net, batch, cache)
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5) and torch.allclose(va, vb, rtol=1e-4, atol=1e-5)
    print("the node cache scores as the full forward")

    # CUDA graphs score as the eager forward: each state alone and together, replayed, and after a table grows
    # (a new tensor, so the graphs are captured again).
    if args.device.startswith("cuda"):
        graphed = mz.Graphed(held.net.net)
        with torch.no_grad():
            for grow in (False, False, True):
                if grow:
                    held.net.grow([12345], [])
                for batch in [[s] for s in real] + [real]:
                    held.net.graphed = None
                    a, _, va = server.outputs(held.net, batch)
                    held.net.graphed = graphed
                    b, _, vb = server.outputs(held.net, batch)
                    assert torch.allclose(a, b, rtol=1e-4, atol=1e-5) and torch.allclose(va, vb, rtol=1e-4, atol=1e-5)
        held.net.graphed = None
        print(f"CUDA graphs score as the eager forward ({len(graphed.graphs)} shapes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

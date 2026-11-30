"""The GPU server end to end on any device, without Rust: a small container,
a load, concurrent scores (which must batch and agree with a direct
forward), a packed score_batch (likewise), a wrong-state refusal, one training step whose container
round-trips with its step incremented, and a failed publication that a retry
does not step twice.

    python server_check.py [--device cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

import server
from model import ABILITY, LEAF, PERMANENT, PLAYER, ROOT, Config, EntitiesNet, plan

CONFIG = Config(d_model=16, heads=2, ffn=24, passes=2, global_layers=2, head_hidden=8, leaf_vocab=40,
                edge_vocab=6, decision_row=39, embed_std=0.5, leaf_dropout=0.1)


def graph(rng: np.random.Generator) -> dict:
    types = [ROOT, PLAYER, PLAYER, PERMANENT, ABILITY, ABILITY]
    edges = [(4, 3, 0), (5, 1, 0)]
    rows, values = [0] * 6, [0.0] * 6
    for parent in range(6):
        for _ in range(int(rng.integers(1, 4))):
            types.append(LEAF)
            rows.append(int(rng.integers(0, 39)))
            values.append(float(rng.normal()))
            edges.append((len(types) - 1, parent, int(rng.integers(0, 6))))
    types.append(LEAF)
    rows.append(39)
    values.append(0.0)
    edges.append((len(types) - 1, 1, 0))
    return {"node_type": np.array(types, np.uint8), "leaf_row": np.array(rows, np.uint32),
            "leaf_value": np.array(values, np.float32), "edges": np.array(edges, np.uint32),
            "candidates": np.array([4, 5], np.uint32)}


def ask(path: str, header: dict, arrays: list) -> dict:
    header = {**header, "arrays": [[n, d, len(a)] for n, d, a in arrays]}
    body = json.dumps(header).encode()
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect(path)
        conn.sendall(struct.pack("<I", len(body)) + body + b"".join(np.ascontiguousarray(a).tobytes() for _, _, a in arrays))
        return json.loads(server.recv_exact(conn, struct.unpack("<I", server.recv_exact(conn, 4))[0]))


def graph_arrays(g: dict) -> list:
    return [("node_type", "u1", g["node_type"]), ("leaf_row", "<u4", g["leaf_row"]),
            ("leaf_value", "<f4", g["leaf_value"]), ("edges", "<u4", g["edges"].reshape(-1)),
            ("candidates", "<u4", g["candidates"])]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(0)
    net = EntitiesNet(CONFIG, torch.randn(EntitiesNet(CONFIG).flat.numel()) * 0.2)
    zeros = np.zeros(net.flat.numel(), np.float32)
    raw = server.write_container(CONFIG, 0, net.flat.detach().numpy(), zeros, zeros)
    sha = hashlib.sha256(raw).hexdigest()
    rng = np.random.default_rng(1)
    graphs = [graph(rng) for _ in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "s.sock")
        threading.Thread(target=server.serve, args=(path, args.device, 256, 0.005), daemon=True).start()
        while not Path(path).exists():
            time.sleep(0.05)
        checks = {}
        checks["not held before load"] = ask(path, {"op": "held", "state": sha}, [])["held"] is False
        ask(path, {"op": "load", "state": sha}, [("container", "u1", np.frombuffer(raw, np.uint8))])
        checks["held after load"] = ask(path, {"op": "held", "state": sha}, [])["held"] is True
        with torch.no_grad():
            want_logits, want_values = net(plan(graphs, CONFIG, "cpu"))
        replies = [None] * len(graphs)

        def score(k: int) -> None:
            replies[k] = ask(path, {"op": "score", "state": sha}, graph_arrays(graphs[k]))
        threads = [threading.Thread(target=score, args=(k,)) for k in range(len(graphs))]
        [t.start() for t in threads]
        [t.join() for t in threads]
        p = plan(graphs, CONFIG, "cpu")
        gap = max(max(abs(a - b) for a, b in zip(replies[k]["logits"], want_logits[lo:hi].tolist()))
                  for k, (lo, hi) in enumerate(p.ranges))
        gap = max(gap, max(abs(replies[k]["value"] - float(want_values[k])) for k in range(len(graphs))))
        checks["8 concurrent scores match a direct batched forward"] = gap < 1e-5
        # A capped config (logit_cap): version 2 containers that round-trip,
        # scores equal to the capped direct forward and within the cap.
        capped_config = Config(**{**CONFIG.__dict__, "logit_cap": 0.05})
        capped_net = EntitiesNet(capped_config, net.flat.detach().clone())
        capped_raw = server.write_container(capped_config, 0, net.flat.detach().numpy(), zeros, zeros)
        capped_sha = hashlib.sha256(capped_raw).hexdigest()
        ask(path, {"op": "load", "state": capped_sha}, [("container", "u1", np.frombuffer(capped_raw, np.uint8))])
        capped_reply = ask(path, {"op": "score", "state": capped_sha}, graph_arrays(graphs[0]))
        with torch.no_grad():
            capped_want, _ = capped_net(plan(graphs[:1], capped_config, "cpu"))
        round_trip = server.read_container(capped_raw)
        checks["a capped container is version 2, round-trips, and scores within its cap"] = (
            struct.unpack_from("<I", capped_raw, 8)[0] == 2 and struct.unpack_from("<I", raw, 8)[0] == 1
            and len(capped_raw) == len(raw) + 4 and round_trip[0].logit_cap == np.float32(0.05)
            and server.write_container(round_trip[0], 0, *round_trip[2:]) == capped_raw
            and max(abs(a - b) for a, b in zip(capped_reply["logits"], capped_want.tolist())) < 1e-6
            and all(abs(x) <= 0.05 for x in capped_reply["logits"]))
        checks["a wrong state is refused"] = "error" in ask(path, {"op": "score", "state": "0" * 64},
                                                             graph_arrays(graphs[0]))
        offsets = lambda key: np.cumsum([0] + [len(g[key]) for g in graphs]).astype(np.uint32)
        packed = [(n, d, np.concatenate([a for g in graphs for nn, _, a in graph_arrays(g) if nn == n]))
                  for n, d, _ in graph_arrays(graphs[0])]
        packed += [("nodes_offsets", "<u4", offsets("node_type")), ("edges_offsets", "<u4", offsets("edges")),
                   ("candidates_offsets", "<u4", offsets("candidates"))]
        batched = ask(path, {"op": "score_batch", "state": sha}, packed)
        checks["a packed score_batch matches a direct batched forward"] = (
            len(batched["logits"]) == len(want_logits) and len(batched["values"]) == len(graphs)
            and max(abs(a - b) for a, b in zip(batched["logits"], want_logits.tolist())) < 1e-5
            and max(abs(a - float(b)) for a, b in zip(batched["values"], want_values)) < 1e-5)
        # The limit splits a packed request: three graphs with a limit of
        # two are two forwards, at most two graphs each, outputs in order.
        sizes = []
        local = server.Model("cpu")
        local.states[sha] = server.State(raw, "cpu")
        local.states[sha].net.register_forward_pre_hook(lambda _, args: sizes.append(args[0].count))
        three = [(n, d, np.concatenate([a for g in graphs[:3] for nn, _, a in graph_arrays(g) if nn == n]))
                 for n, d, _ in graph_arrays(graphs[0])]
        three_offsets = lambda key: np.cumsum([0] + [len(g[key]) for g in graphs[:3]]).astype(np.uint32)
        three = {n: a for n, _, a in three}
        three.update(nodes_offsets=three_offsets("node_type"), edges_offsets=three_offsets("edges"),
                     candidates_offsets=three_offsets("candidates"))
        split = server.score_batch(local, {"state": sha}, three, 2)
        want3 = p.ranges[2][1]
        checks["a packed request splits at the batch limit, in order"] = (
            sizes == [2, 1] and len(split["values"]) == 3
            and max(abs(a - b) for a, b in zip(split["logits"], want_logits[:want3].tolist())) < 1e-5
            and max(abs(a - float(b)) for a, b in zip(split["values"], want_values[:3])) < 1e-5)
        rows = [{"group": k // 2, "first": k % 2 == 0, "selected": k % 2, "advantage": 0.5 - k / 8,
                 "value_target": 0.3} for k in range(len(graphs))]
        def train(out: Path) -> dict:
            return ask(path, {"op": "train", "state": sha, "container_out": str(out), "lr": 1e-3,
                              "value_coefficient": 0.5, "seed": 7, "groups": 4, "rows": rows}, packed)
        load = lambda: ask(path, {"op": "load", "state": sha}, [("container", "u1", np.frombuffer(raw, np.uint8))])
        # Publication fails after the step (no such directory): the stepped
        # state must be dropped, so the retry reloads and steps once.
        failed = train(Path(tmp) / "missing" / "next.bin")
        checks["a failed publication is an error and drops the state"] = (
            "error" in failed and ask(path, {"op": "held", "state": sha}, [])["held"] is False)
        load()
        out = Path(tmp) / "next.bin"
        trained = train(out)
        new = out.read_bytes()
        load()
        clean = server.read_container(train(Path(tmp) / "clean.bin") and (Path(tmp) / "clean.bin").read_bytes())
        # One step, not two: each parameter moves at most about lr (Adam's
        # first step is lr * m / sqrt(v)), and the moments match a clean
        # update's (a second step would nearly double m). On a GPU the
        # gradients are not bit-reproducible: near-zero ones can flip a
        # parameter's step, and cancelling sums differ in their last digits,
        # so the moments are compared to a tolerance scaled to their size.
        retry = server.read_container(new)
        close = lambda a, b: np.allclose(a, b, rtol=1e-2, atol=1e-4 * float(np.abs(b).max()))
        moved = float(np.abs(retry[2] - net.flat.detach().numpy()).max())
        retry_detail = {"steps": [clean[1], retry[1]], "max_parameter_move": moved,
                        "moment_max_abs_gap": [float(np.abs(a - b).max()) for a, b in zip(clean[3:], retry[3:])],
                        "moment_max_abs": [float(np.abs(b).max()) for b in retry[3:]]}
        checks["the retry equals a clean update"] = (
            clean[1] == retry[1] == 1 and moved <= 1e-3 * 1.001 and all(close(a, b) for a, b in zip(clean[3:], retry[3:])))
        config, step, values, m, v = server.read_container(new)
        checks["train writes the next container, step 1"] = (
            "error" not in trained and step == 1
            and config == Config(**{**CONFIG.__dict__, "embed_std": float(np.float32(CONFIG.embed_std)),
                                    "leaf_dropout": float(np.float32(CONFIG.leaf_dropout))}) and trained["state"] == hashlib.sha256(new).hexdigest())
        checks["parameters and moments moved"] = bool(np.any(values != net.flat.detach().numpy()) and np.any(m) and np.any(v))
        checks["the old state is dropped, the new one held"] = (
            ask(path, {"op": "held", "state": sha}, [])["held"] is False
            and ask(path, {"op": "held", "state": trained["state"]}, [])["held"] is True)
    print(json.dumps({"checks": checks, "score_gap": gap, "train": trained, "retry": retry_detail}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

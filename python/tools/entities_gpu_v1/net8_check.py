"""Checks the batched net-8 (``net8.py``) against the per-decision torch
net-8 (``mtg_kernel_rl.model.KernelPolicyValueNet.forward``, the numerical
reference the Rust net-8 is tested against) on random decisions with edge
cases: no edges, no action refs, a self-loop edge, repeated and padding
cards. The same seeded parameters score each decision alone and the whole
set in one batch. Then the server's net-8 ops end to end: a load, a packed
score (equal to the direct forward), and one training step from a state
with prior Adam moments, against a reference written from the Rust update's
definition (the per-decision forward, the GAE loss over groups, Adam with
f64 bias correction, the scorer bias anchor and padding row unchanged).

    python net8_check.py [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import sys
import math
from types import SimpleNamespace

import numpy as np
import torch

import hashlib
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path

import server
from net8 import FIELDS, Net8, pack, packed


def decision(rng: np.random.Generator, k: int) -> dict:
    objects, actions = int(rng.integers(1, 12)), int(rng.integers(1, 6))
    edges = 0 if k % 4 == 0 else int(rng.integers(1, 10))
    refs = 0 if k % 5 == 1 else int(rng.integers(1, 8))
    src, tgt = rng.integers(0, objects, edges), rng.integers(0, objects, edges)
    if edges:
        tgt[0] = src[0]  # a self-loop counts twice
    cards = rng.integers(0, 40, objects)
    cards[0] = 0  # the padding card
    if objects > 1:
        cards[1] = cards[-1]
    f = lambda *shape: rng.normal(size=shape).astype(np.float32)
    return {"state": f(219), "object_features": f(objects, 98), "object_card_ids": cards,
            "object_groups": rng.integers(0, 20, objects), "edge_features": f(edges, 41),
            "edge_source_indices": src, "edge_target_indices": tgt, "action_features": f(actions, 195),
            "action_ref_features": f(refs, 25), "action_ref_action_indices": rng.integers(0, actions, refs),
            "action_ref_node_indices": rng.integers(0, objects, refs)}


def reference(net: Net8, d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-decision forward, without its schema-digest checks."""
    t = lambda x, dtype: torch.as_tensor(np.asarray(x), dtype=dtype)
    encoded = SimpleNamespace(
        state=t(d["state"], torch.float32), object_features=t(d["object_features"], torch.float32),
        object_card_ids=t(d["object_card_ids"], torch.long), object_groups=t(d["object_groups"], torch.long),
        edge_features=t(d["edge_features"], torch.float32).reshape(-1, 41),
        edge_source_indices=t(d["edge_source_indices"], torch.long),
        edge_target_indices=t(d["edge_target_indices"], torch.long),
        action_features=t(d["action_features"], torch.float32),
        action_ref_features=t(d["action_ref_features"], torch.float32).reshape(-1, 25),
        action_ref_action_indices=t(d["action_ref_action_indices"], torch.long),
        action_ref_node_indices=t(d["action_ref_node_indices"], torch.long))
    validate, net._validate_encoded = net._validate_encoded, lambda _: None
    try:
        return net.forward(encoded)
    finally:
        net._validate_encoded = validate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(0)
    net = Net8()
    net.reset_seeded_parameters(7)
    rng = np.random.default_rng(1)
    decisions = [decision(rng, k) for k in range(40)]
    with torch.no_grad():
        want = [reference(net, d) for d in decisions]
    flat = net.flat()
    gpu = Net8(flat).to(args.device)
    with torch.no_grad():
        logits, values = gpu.forward_batch(pack(decisions, args.device))
        logits, values = logits.cpu(), values.cpu()
    b = pack(decisions, "cpu")
    gap = max(max(float((logits[lo:hi] - w[0]).abs().max()), abs(float(values[k] - w[1])))
              for k, ((lo, hi), w) in enumerate(zip(b.ranges, want)))
    scale = max(max(float(w[0].abs().max()), abs(float(w[1]))) for w in want)
    round_trip = torch.equal(Net8(flat).flat(), flat)
    checks = {"batched forward matches the per-decision forward": gap < 1e-4,
              "flat parameters round-trip": round_trip and flat.numel() == 1230994}
    checks.update(server_checks(net, decisions, want, rng))
    print(json.dumps({"decisions": len(decisions), "max_abs_gap": gap, "max_abs_output": scale,
                      "checks": checks}, indent=1))
    return 0 if all(checks.values()) else 1


def ask(path: str, header: dict, arrays: dict) -> dict:
    items = [(k, np.ascontiguousarray(a)) for k, a in arrays.items()]
    header = {**header, "arrays": [[k, a.dtype.str, a.size] for k, a in items]}
    body = json.dumps(header).encode()
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect(path)
        conn.sendall(struct.pack("<I", len(body)) + body + b"".join(a.tobytes() for _, a in items))
        return json.loads(server.recv_exact(conn, struct.unpack("<I", server.recv_exact(conn, 4))[0]))


def reference_step(net: Net8, decisions: list, rows: list, groups: int, lr: float, c: float, step: int,
                   m: list, v: list) -> tuple[list, list, list]:
    """The Rust GAE update of ``net``: returns the next (params, m, v) per tensor."""
    params = list(net.parameters())
    net.zero_grad(set_to_none=True)
    total = 0.0
    for d, r in zip(decisions, rows):
        logits, value = reference(net, d)
        total = total - r["advantage"] * torch.log_softmax(logits, 0)[r["selected"]]
        if r["first"]:
            total = total + c * (value - r["value_target"]) ** 2
    (total / groups).backward()
    t = step + 1
    bc1, bc2 = 1 - 0.9 ** t, 1 - 0.999 ** t
    out_p, out_m, out_v = [], [], []
    for k, p in enumerate(params):
        g = p.grad.double() if p.grad is not None else torch.zeros_like(p, dtype=torch.float64)
        if p is net.scorer[2].bias:
            out_p.append(p.detach().clone()), out_m.append(torch.zeros_like(p)), out_v.append(torch.zeros_like(p))
            continue
        mk = 0.9 * m[k].double() + 0.1 * g
        vk = 0.999 * v[k].double() + 0.001 * g * g
        out_p.append((p.double() - (lr / bc1) * mk / (vk.sqrt() / math.sqrt(bc2) + 1e-8)).float().detach())
        out_m.append(mk.float()), out_v.append(vk.float())
    return out_p, out_m, out_v


def server_checks(net: Net8, decisions: list, want: list, rng: np.random.Generator) -> dict:
    flat = net.flat().numpy()
    sha = hashlib.sha256(flat.tobytes()).hexdigest()
    arrays = packed(decisions)
    checks = {}
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        path = str(Path(tmp) / "n.sock")
        threading.Thread(target=server.serve, args=(path, "cpu", 16, 0.001), daemon=True).start()
        while not Path(path).exists():
            time.sleep(0.05)
        ask(path, {"op": "net8_load", "state": sha}, {"values": flat})
        reply = ask(path, {"op": "net8_score_batch", "state": sha}, arrays)
        b = pack(decisions, "cpu")
        checks["packed scores (forwards of 16) match the per-decision forward"] = all(
            np.allclose(reply["logits"][lo:hi], w[0].numpy(), atol=1e-4) and abs(reply["values"][k] - float(w[1])) < 1e-4
            for k, ((lo, hi), w) in enumerate(zip(b.ranges, want)))
        # Rows: 40 decisions in 25 groups (some groups have two substeps,
        # which share their group's advantage and target, as Rust sends them).
        rows, group = [], -1
        for k, d in enumerate(decisions):
            first = k % 3 != 2
            if first:
                group, advantage, target = group + 1, float(rng.normal()), float(rng.normal())
            rows.append({"group": group, "first": first, "selected": int(rng.integers(0, len(d["action_features"]))),
                         "advantage": advantage, "value_target": target})
        groups, lr, c, step = group + 1, 1e-3, 0.5, 3
        params = list(net.parameters())
        m = [torch.from_numpy(rng.normal(scale=1e-3, size=p.shape).astype(np.float32)) for p in params]
        v = [torch.from_numpy(rng.uniform(1e-8, 1e-6, size=p.shape).astype(np.float32)) for p in params]
        bias = next(k for k, p in enumerate(params) if p is net.scorer[2].bias)
        # The anchored bias and the padding card never get a gradient, so
        # their moments are zero in any real state.
        m[bias].zero_(), v[bias].zero_()
        m[0][0].zero_(), v[0][0].zero_()
        anchor = float(net.scorer[2].bias.detach()[0])
        out = Path(tmp) / "next.bin"
        trained = ask(path, {"op": "net8_train", "lr": lr, "value_coefficient": c, "step": step, "groups": groups,
                             "rows": rows, "anchor": anchor, "out": str(out)},
                      {"values": flat, "first_moments": torch.cat([x.reshape(-1) for x in m]).numpy(),
                       "second_moments": torch.cat([x.reshape(-1) for x in v]).numpy(), **arrays})
        got = np.frombuffer(out.read_bytes(), "<f4").reshape(3, -1)
        want_p, want_m, want_v = reference_step(net, decisions, rows, groups, lr, c, step, m, v)
        flat_of = lambda xs: torch.cat([x.reshape(-1) for x in xs]).numpy()
        moved = float(np.abs(got[0] - flat).max())
        checks["the training step matches the Rust update's definition"] = (
            "error" not in trained and moved > 1e-5
            and float(np.abs(got[0] - flat_of(want_p)).max()) < 1e-5 * max(1.0, moved / 1e-3)
            and np.allclose(got[1], flat_of(want_m), rtol=1e-3, atol=1e-7)
            and np.allclose(got[2], flat_of(want_v), rtol=1e-3, atol=1e-10))
        net_out = Net8(torch.from_numpy(got[0].copy()))
        bias_slice = slice(sum(p.numel() for p in params[:bias]), sum(p.numel() for p in params[:bias + 1]))
        checks["scorer bias at its anchor with zero moments"] = (
            float(net_out.scorer[2].bias.detach()[0]) == anchor and not got[1][bias_slice].any() and not got[2][bias_slice].any())
        checks["padding card row unchanged"] = torch.equal(net_out.card_embedding.weight[0].detach(),
                                                           net.card_embedding.weight[0].detach())
        checks["reported loss terms are the update's sums"] = (
            "error" not in trained and len(trained["selected"]) == len(rows)
            and abs(trained["loss"] - (trained["policy_sum"] + c * trained["value_sum"]) / groups) < 1e-5)
        checks.update(ppo_checks(path, Path(tmp), {"lr": lr, "value_coefficient": c, "step": step, "groups": groups,
                                                   "rows": rows, "anchor": anchor},
                                 {"values": flat, "first_moments": torch.cat([x.reshape(-1) for x in m]).numpy(),
                                  "second_moments": torch.cat([x.reshape(-1) for x in v]).numpy(), **arrays},
                                 flat_of(want_p), flat_of(want_m), flat_of(want_v)))
        checks.update(first_step_checks(path, Path(tmp), rng))
        checks.update(eviction_checks(path, decisions))
    return checks


def ppo_checks(path: str, tmp: Path, header: dict, arrays: dict, want_p, want_m, want_v) -> dict:
    """PPO in one minibatch starts at ratio one, where its gradient is the GAE
    one: the update matches the Rust GAE step. In minibatches of 10 decisions
    (25 here) it takes 3 Adam steps and records the true step count; in two
    passes of minibatches of 4, 14 (7 per pass). Moments sent without their
    recorded count are refused."""
    checks = {}
    try:
        server.PPO_CLIP, server.MINIBATCH = 0.2, 1000
        sha = hashlib.sha256(np.ascontiguousarray(arrays["values"], "<f4").tobytes()).hexdigest()
        reply = ask(path, {"op": "net8_train", **header, "out": str(tmp / "ppo-unknown.bin")}, arrays)
        checks["PPO refuses moments without their recorded Adam count"] = "error" in reply
        server.ADAM_STEPS[sha] = header["step"]
        out = tmp / "ppo-one.bin"
        reply = ask(path, {"op": "net8_train", **header, "out": str(out)}, arrays)
        got = np.frombuffer(out.read_bytes(), "<f4").reshape(3, -1)
        moved = float(np.abs(got[0] - arrays["values"]).max())
        checks["PPO in one minibatch matches the GAE step"] = (
            "error" not in reply and float(np.abs(got[0] - want_p).max()) < 1e-5 * max(1.0, moved / 1e-3)
            and np.allclose(got[1], want_m, rtol=1e-3, atol=1e-7) and np.allclose(got[2], want_v, rtol=1e-3, atol=1e-10))
        server.MINIBATCH = 10
        out = tmp / "ppo-three.bin"
        reply = ask(path, {"op": "net8_train", **header, "out": str(out)}, arrays)
        values = np.frombuffer(out.read_bytes(), "<f4").reshape(3, -1)[0]
        sha = hashlib.sha256(values.tobytes()).hexdigest()
        checks["PPO in minibatches of 10 takes 3 Adam steps and records the true count"] = (
            "error" not in reply and server.ADAM_STEPS.get(sha) == header["step"] + 3
            and len(reply["selected"]) == len(header["rows"]))
        server.MINIBATCH, server.EPOCHS = 4, 2
        out = tmp / "ppo-two-passes.bin"
        reply = ask(path, {"op": "net8_train", **header, "out": str(out)}, arrays)
        values = np.frombuffer(out.read_bytes(), "<f4").reshape(3, -1)[0]
        sha = hashlib.sha256(values.tobytes()).hexdigest()
        checks["PPO in two passes of minibatches of 4 takes 14 Adam steps"] = (
            "error" not in reply and server.ADAM_STEPS.get(sha) == header["step"] + 14)
    finally:
        server.PPO_CLIP, server.MINIBATCH, server.EPOCHS = 0.0, 64, 1
    return checks


def eviction_checks(path: str, decisions: list) -> dict:
    """The server keeps its eight most recently used states: after nine
    more loads the first net is gone, and scoring it fails with the refusal
    the Rust client (`net8_remote_v1`) answers by sending the net again,
    after which it scores."""
    arrays = packed(decisions[:4])
    nets = []
    for k in range(9):
        net = Net8()
        net.reset_seeded_parameters(100 + k)
        values = net.flat().numpy()
        nets.append((hashlib.sha256(values.tobytes()).hexdigest(), values))
    for sha, values in nets:
        ask(path, {"op": "net8_load", "state": sha}, {"values": values})
    first, values = nets[0]
    refused = ask(path, {"op": "net8_score_batch", "state": first}, arrays)
    ask(path, {"op": "net8_load", "state": first}, {"values": values})
    scored = ask(path, {"op": "net8_score_batch", "state": first}, arrays)
    return {"an evicted net is refused as not held, and scores once sent again":
            "server does not hold state" in str(refused.get("error", "")) and "error" not in scored
            and len(scored["values"]) == 4}


def train_twice_reference(net: Net8, steps: list, lr: float, c: float) -> list:
    """The reference's (params, m, v) after each of ``steps`` (decisions, rows, groups), from step 0."""
    params = list(net.parameters())
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    out = []
    for k, (decisions, rows, groups) in enumerate(steps):
        p_next, m, v = reference_step(net, decisions, rows, groups, lr, c, k, m, v)
        with torch.no_grad():
            for p, value in zip(params, p_next):
                p.copy_(value)
        out.append((p_next, m, v))
    return out


def first_step_checks(path: str, tmp: Path, rng: np.random.Generator) -> dict:
    """A first update (step 0, zero moments) whose decisions have no edges and
    no action refs, then a resumed update with both: every parameter and
    moment matches the dense reference after each, so the unused encoders'
    moments exist after the first step and decay in the second."""
    net = Net8()
    net.reset_seeded_parameters(11)
    bare = []
    for k in range(6):
        d = decision(rng, 1)
        for key, width in (("edge_features", 41), ("action_ref_features", 25)):
            d[key] = np.zeros((0, width), np.float32)
        for key in ("edge_source_indices", "edge_target_indices", "action_ref_action_indices", "action_ref_node_indices"):
            d[key] = np.zeros(0, np.int64)
        bare.append(d)
    full = [decision(rng, 3) for _ in range(6)]
    row = lambda d, g: {"group": g, "first": True, "selected": int(rng.integers(0, len(d["action_features"]))),
                        "advantage": float(rng.normal()), "value_target": float(rng.normal())}
    steps = [(bare, [row(d, g) for g, d in enumerate(bare)], 6), (full, [row(d, g) for g, d in enumerate(full)], 6)]
    lr, c = 1e-3, 0.5
    reference = train_twice_reference(Net8(net.flat()), steps, lr, c)
    flat_of = lambda xs: torch.cat([x.reshape(-1) for x in xs]).numpy()
    values = net.flat().numpy()
    first = second = np.zeros_like(values)
    anchor = float(net.scorer[2].bias.detach()[0])
    ok, gaps = [], []
    for k, ((decisions, rows, groups), (want_p, want_m, want_v)) in enumerate(zip(steps, reference)):
        out = tmp / f"step-{k}.bin"
        reply = ask(path, {"op": "net8_train", "lr": lr, "value_coefficient": c, "step": k, "groups": groups,
                           "rows": rows, "anchor": anchor, "out": str(out)},
                    {"values": values, "first_moments": first, "second_moments": second, **packed(decisions)})
        if "error" in reply:
            ok.append(False)
            break
        values, first, second = np.frombuffer(out.read_bytes(), "<f4").reshape(3, -1).copy()
        # The worst gaps, reported whatever the verdict (a device's float order shows here).
        gaps.append({"step": k, "values_max_abs": float(np.abs(values - flat_of(want_p)).max()),
                     "first_max_rel": float((np.abs(first - flat_of(want_m)) / (np.abs(flat_of(want_m)) + 1e-8)).max()),
                     "second_max_rel": float((np.abs(second - flat_of(want_v)) / (np.abs(flat_of(want_v)) + 1e-11)).max())})
        # Adam divides each gradient by its own running size, so a parameter
        # whose gradient is near zero turns float-order differences between
        # devices into visible step differences: the bound is 5% of one step.
        ok.append(float(np.abs(values - flat_of(want_p)).max()) < 0.05 * lr
                  and np.allclose(first, flat_of(want_m), rtol=1e-3, atol=1e-8)
                  and np.allclose(second, flat_of(want_v), rtol=1e-3, atol=1e-11))
    print(json.dumps({"two_step_gaps": gaps}), file=sys.stderr)
    return {"a first step without edges or refs, then one with both, match the dense reference": len(ok) == 2 and all(ok)}


if __name__ == "__main__":
    raise SystemExit(main())

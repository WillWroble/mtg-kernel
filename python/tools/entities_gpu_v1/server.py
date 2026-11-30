"""The entities net on the GPU for the RT1 trainer: batched inference for
every collection thread, and the update's GAE loss and Adam step.

    python server.py --socket PATH [--device cuda] [--max-batch 256] [--wait-us 300]
        [--stats SECONDS]

``--stats`` logs the server's timings every that many seconds (a JSON line
on stdout per window with any requests; see ``Stats``).

The Rust side (``e_learner_v1``, with ``MTG_ENTITIES_SERVER=PATH``) connects
over a Unix socket. The train-state container (``MTGENT1``, written by Rust's
``encode_e_state_v1``) stays the source of truth: the server loads one,
scores with it, and writes the next one after an update, in the same format.

Framing, both ways: a little-endian u32 header length, a JSON header, then
the header's arrays back to back (``arrays``: [name, dtype, count] in order).
Requests (``op``):
  held   {state}: {held}, whether the server holds that state.
  load   {state} + the container's bytes: holds that state.
  score  {state} + one graph's arrays: {logits, value} (batched with other
         connections' scores by the server).
  score_batch {state} + graphs packed as for train (no rows): {logits,
         values}, every graph's logits concatenated in order (the client
         batches; forwards of at most --max-batch graphs).
  train  {state, container_out, lr, value_coefficient, seed, groups, rows}
         + the rows' graphs packed with offsets: trains one Adam step, writes
         container_out, and returns {state, policy_term, value_term, loss}.
Every request names the state it expects; a mismatch is an error.

net-8 (``net8.py``; decisions packed as ``net8.packed`` gives them):
  net8_load  {state} + ``values`` (the Rust-ordered f32 parameters, whose
             hex SHA-256 is the state): holds that net for scoring.
  net8_score_batch {state} + packed decisions: {logits, values}, in forwards
             of at most --max-batch decisions.
  net8_train {lr, value_coefficient, step, groups, rows, anchor, out} +
             ``values``, ``first_moments``, ``second_moments`` and packed
             decisions: one Adam step of the GAE loss from that state (not a
             held one); writes the next parameters and moments to ``out``
             (f32le, those three concatenated) and returns {policy_sum,
             value_sum, loss, selected: per row [logit, log-probability,
             value]}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import queue
import socket
import socketserver
import struct
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from model import LEAF, Config, EntitiesNet, gae_loss, gae_terms, plan
from net8 import Net8
from net8 import batch as net8_batch
from net8 import select as net8_select

MAGIC = b"MTGENT1\0"
CONFIG_FIELDS = ("d_model", "heads", "ffn", "passes", "global_layers", "head_hidden", "leaf_vocab",
                 "edge_vocab", "decision_row")
GRAPH_ARRAYS = (("node_type", "u1"), ("leaf_row", "<u4"), ("leaf_value", "<f4"), ("edges", "<u4"),
                ("candidates", "<u4"))
# A training forward takes graphs until either budget would be exceeded (a
# graph alone always fits): memory grows with nodes and with each graph's
# all-pairs global attention, (1 + internal nodes) squared.
TRAIN_NODES = 60_000
TRAIN_PAIRS = 1_000_000


def train_chunks(graphs: list[dict]) -> list[tuple[int, int]]:
    """Consecutive [lo, hi) ranges of ``graphs`` within the training budgets."""
    chunks, lo, nodes, pairs = [], 0, 0, 0
    for k, g in enumerate(graphs):
        n = len(g["node_type"])
        w = 1 + int(np.count_nonzero(g["node_type"] != LEAF))
        if k > lo and (nodes + n > TRAIN_NODES or pairs + w * w > TRAIN_PAIRS):
            chunks.append((lo, k))
            lo, nodes, pairs = k, 0, 0
        nodes, pairs = nodes + n, pairs + w * w
    if lo < len(graphs):
        chunks.append((lo, len(graphs)))
    return chunks


def read_container(raw: bytes):
    """Version 1, or version 2 with the logit cap after the leaf dropout
    (the Rust ``decode_e_state_v1``)."""
    version = struct.unpack_from("<I", raw, 8)[0] if raw[:8] == MAGIC else None
    if version not in (1, 2):
        raise ValueError("not an entities train-state container")
    sizes = struct.unpack_from("<9Q", raw, 12)
    embed_std, leaf_dropout = struct.unpack_from("<2f", raw, 84)
    logit_cap = struct.unpack_from("<f", raw, 92)[0] if version == 2 else 0.0
    if (version == 1) != (logit_cap == 0.0) or not logit_cap >= 0.0:
        raise ValueError("invalid entities logit cap")
    header = 100 + 4 * (version == 2)
    step = struct.unpack_from("<Q", raw, header - 8)[0]
    config = Config(**dict(zip(CONFIG_FIELDS, sizes)), embed_std=embed_std, leaf_dropout=leaf_dropout,
                    logit_cap=logit_cap)
    floats = np.frombuffer(raw, "<f4", offset=header)
    n = len(floats) // 3
    if len(floats) != 3 * n:
        raise ValueError("entities container length")
    return config, step, floats[:n], floats[n:2 * n], floats[2 * n:]


def write_container(config: Config, step: int, values, m, v) -> bytes:
    """Version 2 for a capped config, else version 1, byte for byte as the
    Rust ``encode_e_state_v1``."""
    capped = config.logit_cap != 0.0
    head = MAGIC + struct.pack("<I", 2 if capped else 1) + struct.pack("<9Q", *(getattr(config, f) for f in CONFIG_FIELDS))
    head += struct.pack("<2f", config.embed_std, config.leaf_dropout)
    head += (struct.pack("<f", config.logit_cap) if capped else b"") + struct.pack("<Q", step)
    return head + b"".join(np.ascontiguousarray(x, "<f4").tobytes() for x in (values, m, v))


def recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        chunk = conn.recv(min(n - got, 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


class Stats:
    """The server's timings over a window: seconds and counts per stage,
    summed over threads (handler stages overlap, so they can exceed the
    window), and the scoring batch sizes. Stages: client_gap (a connection
    waiting for its next request: the client's own time), recv (reading and
    decoding a request), queue (a score request waiting for its batch),
    reply_wait (a handler waiting for its score, queue included), send;
    the batcher's gather (filling a batch), plan, forward (including the copy
    back), unpack (logits to lists and replies); train, and its parts
    train_unpack, train_masks, train_plan, train_backward (forward, loss and
    backward), train_step_write (the Adam step and the container)."""

    def __init__(self, every: float | None):
        self.every, self.lock = every, threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.seconds, self.counts, self.sizes = Counter(), Counter(), Counter()
        self.started = time.perf_counter()

    def add(self, stage: str, seconds: float) -> None:
        if self.every:
            with self.lock:
                self.seconds[stage] += seconds
                self.counts[stage] += 1

    def batch(self, size: int) -> None:
        if self.every:
            with self.lock:
                self.sizes[size] += 1

    def run(self) -> None:
        while True:
            time.sleep(self.every)
            with self.lock:
                if self.counts:
                    batches = sum(self.sizes.values())
                    print(json.dumps({
                        "window_s": round(time.perf_counter() - self.started, 2),
                        "seconds": {k: round(v, 3) for k, v in sorted(self.seconds.items())},
                        "counts": dict(sorted(self.counts.items())),
                        "batches": batches,
                        "mean_batch": round(sum(k * v for k, v in self.sizes.items()) / max(batches, 1), 1),
                        "max_batch": max(self.sizes, default=0)}), flush=True)
                self.reset()


STATS = Stats(None)


def recv_message(conn: socket.socket):
    start = time.perf_counter()
    size = struct.unpack("<I", recv_exact(conn, 4))[0]
    arrived = time.perf_counter()
    STATS.add("client_gap", arrived - start)
    header = json.loads(recv_exact(conn, size))
    arrays = {}
    for name, dtype, count in header.get("arrays", []):
        size = np.dtype(dtype).itemsize * count
        arrays[name] = np.frombuffer(recv_exact(conn, size), dtype)
    STATS.add("recv", time.perf_counter() - arrived)
    return header, arrays


def send_json(conn: socket.socket, value: dict) -> None:
    body = json.dumps(value).encode()
    conn.sendall(struct.pack("<I", len(body)) + body)


def graph(arrays: dict, prefix: str = "") -> dict:
    g = {name: arrays[prefix + name] for name, _ in GRAPH_ARRAYS}
    g["edges"] = g["edges"].reshape(-1, 3)
    return g


class State:
    """One train state: the network, its Adam moments and step."""

    def __init__(self, raw: bytes, device: str):
        config, self.step, values, m, v = read_container(raw)
        self.net = EntitiesNet(config, torch.from_numpy(values.copy())).to(device)
        self.opt = torch.optim.Adam([self.net.flat], betas=(0.9, 0.999), eps=1e-8)
        if self.step:
            self.opt.state[self.net.flat] = {"step": torch.tensor(float(self.step)),
                                             "exp_avg": torch.from_numpy(m.copy()).to(device),
                                             "exp_avg_sq": torch.from_numpy(v.copy()).to(device)}


class Net8Held:
    """A net-8 held for scoring."""

    def __init__(self, values: np.ndarray, device: str):
        self.net = Net8(torch.from_numpy(values.copy())).to(device).eval()


class Model:
    """The held states, by container (or net-8 parameter) SHA-256: the last
    ``capacity`` used (learners and their opponents)."""

    def __init__(self, device: str, capacity: int = 8):
        self.device, self.capacity, self.lock = device, capacity, threading.Lock()
        self.states: dict[str, State] = {}

    def held(self, sha: str) -> bool:
        return sha in self.states

    def load(self, sha: str, raw: bytes) -> None:
        with self.lock:
            if sha in self.states:
                return
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("container does not have the named state")
            self.put(sha, State(raw, self.device))

    def put(self, sha: str, state: State) -> None:
        self.states.pop(sha, None)
        self.states[sha] = state
        while len(self.states) > self.capacity:
            self.states.pop(next(iter(self.states)))

    def get(self, sha: str) -> State:
        if sha not in self.states:
            raise ValueError(f"server does not hold state {sha}")
        state = self.states.pop(sha)
        self.states[sha] = state  # most recently used last
        return state


class Batcher(threading.Thread):
    """Scores pending requests together: waits up to ``wait`` seconds after
    the first for more, at most ``max_batch`` per forward."""

    def __init__(self, model: Model, max_batch: int, wait: float):
        super().__init__(daemon=True)
        self.model, self.max_batch, self.wait, self.pending = model, max_batch, wait, queue.Queue()

    def run(self) -> None:
        while True:
            batch = [self.pending.get()]
            first = time.perf_counter()
            deadline = first + self.wait
            while len(batch) < self.max_batch:
                try:
                    batch.append(self.pending.get(timeout=max(0.0, deadline - time.perf_counter())))
                except queue.Empty:
                    break
            gathered = time.perf_counter()
            STATS.add("gather", gathered - first)
            STATS.batch(len(batch))
            for request in batch:
                STATS.add("queue", gathered - request[3])
            by_state: dict[str, list] = {}
            for request in batch:
                by_state.setdefault(request[0], []).append(request)
            for sha, requests in by_state.items():
                try:
                    with self.model.lock, torch.no_grad():
                        net = self.model.get(sha).net
                        t0 = time.perf_counter()
                        p = plan([request[1] for request in requests], net.c, self.model.device)
                        t1 = time.perf_counter()
                        logits, values = net(p)
                        logits, values = logits.cpu(), values.cpu()
                        t2 = time.perf_counter()
                        logits, values = logits.tolist(), values.tolist()
                    for k, request in enumerate(requests):
                        lo, hi = p.ranges[k]
                        request[2].put({"logits": logits[lo:hi], "value": values[k]})
                    STATS.add("plan", t1 - t0)
                    STATS.add("forward", t2 - t1)
                    STATS.add("unpack", time.perf_counter() - t2)
                except Exception as error:  # noqa: BLE001 - every waiting client gets the error
                    for _, _, reply, _ in requests:
                        reply.put({"error": str(error)})


def dropout_masks(graphs: list[dict], rows: list[dict], config: Config, seed: int) -> list[np.ndarray]:
    """Each row's leaf visibility: one stream per group (seed, group ordinal),
    drawn in substep order; the deciding player's leaf is always visible."""
    streams, masks = {}, []
    for g, row in zip(graphs, rows):
        rng = streams.setdefault(row["group"], np.random.default_rng([seed, row["group"]]))
        leaf = g["node_type"] == LEAF
        keep = rng.random(len(leaf)) >= config.leaf_dropout
        masks.append(leaf & (keep | (g["leaf_row"] == config.decision_row)))
    return masks


def packed_graphs(arrays: dict) -> list[dict]:
    """The graphs of a packed request: each array concatenated over the
    graphs, with ``nodes``/``edges``/``candidates`` offsets."""
    offsets = {name: arrays[name + "_offsets"].astype(np.int64) for name in ("nodes", "edges", "candidates")}
    graphs = []
    for k in range(len(offsets["nodes"]) - 1):
        n0, n1 = offsets["nodes"][k:k + 2]
        e0, e1 = offsets["edges"][k:k + 2]
        c0, c1 = offsets["candidates"][k:k + 2]
        graphs.append({"node_type": arrays["node_type"][n0:n1], "leaf_row": arrays["leaf_row"][n0:n1],
                       "leaf_value": arrays["leaf_value"][n0:n1],
                       "edges": arrays["edges"][3 * e0:3 * e1].reshape(-1, 3),
                       "candidates": arrays["candidates"][c0:c1]})
    return graphs


def score_batch(model: Model, header: dict, arrays: dict, max_batch: int) -> dict:
    """The held state's outputs on a packed batch of graphs, in forwards of
    at most ``max_batch`` graphs: every graph's logits concatenated in
    order, and one value per graph."""
    graphs = packed_graphs(arrays)
    logits, values = [], []
    for lo in range(0, len(graphs), max_batch):
        part = graphs[lo:lo + max_batch]
        STATS.batch(len(part))
        with model.lock, torch.no_grad():
            net = model.get(header["state"]).net
            t0 = time.perf_counter()
            p = plan(part, net.c, model.device)
            t1 = time.perf_counter()
            out = net(p)
            out = [x.cpu() for x in out]
            t2 = time.perf_counter()
        logits += out[0].tolist()
        values += out[1].tolist()
        STATS.add("plan", t1 - t0)
        STATS.add("forward", t2 - t1)
        STATS.add("unpack", time.perf_counter() - t2)
    return {"logits": logits, "values": values}


def net8_load(model: Model, header: dict, arrays: dict) -> dict:
    values = arrays["values"]
    with model.lock:
        if header["state"] not in model.states:
            if hashlib.sha256(values.tobytes()).hexdigest() != header["state"]:
                raise ValueError("net-8 parameters do not have the named state")
            model.put(header["state"], Net8Held(values, model.device))
    return {"state": header["state"]}


def net8_score_batch(model: Model, header: dict, arrays: dict, max_batch: int) -> dict:
    """The held net-8's outputs on packed decisions, in order."""
    count = len(arrays["objects"])
    logits, values = [], []
    for lo in range(0, count, max_batch):
        hi = min(lo + max_batch, count)
        STATS.batch(hi - lo)
        with model.lock, torch.no_grad():
            net = model.get(header["state"]).net
            t0 = time.perf_counter()
            b = net8_batch(net8_select(arrays, lo, hi), model.device)
            t1 = time.perf_counter()
            out = [x.cpu() for x in net.forward_batch(b)]
            t2 = time.perf_counter()
        logits += out[0].tolist()
        values += out[1].tolist()
        STATS.add("plan", t1 - t0)
        STATS.add("forward", t2 - t1)
        STATS.add("unpack", time.perf_counter() - t2)
    return {"logits": logits, "values": values}


NET8_TRAIN_DECISIONS = 4096  # decisions per training forward


def net8_train(model: Model, header: dict, arrays: dict) -> dict:
    """One Adam step of net-8's GAE loss (the Rust ``train_step_gae``):
    loss = (sum_rows -advantage * log p(selected) + c * sum_first (V - T)^2)
    / groups, the advantages already normalized; ``scorer.2.bias`` keeps its
    anchor (no gradient, zero moments) and the padding card gets no gradient
    (``padding_idx``). Adam: betas (0.9, 0.999), eps 1e-8."""
    device, rows, groups = model.device, header["rows"], header["groups"]
    net = Net8(torch.from_numpy(arrays["values"].copy())).to(device)
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=header["lr"], betas=(0.9, 0.999), eps=1e-8)
    if header["step"]:
        offset = 0
        for p in params:
            n = p.numel()
            moments = [torch.from_numpy(arrays[k][offset:offset + n].copy()).view_as(p).to(device)
                       for k in ("first_moments", "second_moments")]
            opt.state[p] = {"step": torch.tensor(float(header["step"])), "exp_avg": moments[0], "exp_avg_sq": moments[1]}
            offset += n
    count, coefficient = len(arrays["objects"]), header["value_coefficient"]
    policy = value = 0.0
    selected = []
    opt.zero_grad(set_to_none=True)
    for lo in range(0, count, NET8_TRAIN_DECISIONS):
        hi = min(lo + NET8_TRAIN_DECISIONS, count)
        t0 = time.perf_counter()
        b = net8_batch(net8_select(arrays, lo, hi), device)
        t1 = time.perf_counter()
        logits, values = net.forward_batch(b)
        p_term, v_term, chosen = gae_terms(logits, values, b.ranges, rows[lo:hi], groups)
        (p_term + coefficient * v_term).backward()
        policy, value = policy + p_term.item(), value + v_term.item()
        selected.append(chosen.cpu())
        STATS.add("train_plan", t1 - t0)
        STATS.add("train_backward", time.perf_counter() - t1)
    t0 = time.perf_counter()
    # The Rust Adam is dense: a parameter with no gradient this step (an
    # encoder no decision in the batch used, the anchored bias) still has its
    # moments decayed, and created on the first step.
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    bias = net.scorer[2].bias
    bias.grad.zero_()
    opt.step()
    with torch.no_grad():
        bias.fill_(header["anchor"])
    state = [opt.state[p] for p in params]
    opt.state[bias]["exp_avg"].zero_()
    opt.state[bias]["exp_avg_sq"].zero_()
    out = Path(header["out"])
    partial = out.with_name(out.name + ".partial")
    partial.write_bytes(b"".join(np.ascontiguousarray(x, "<f4").tobytes() for x in (
        net.flat().cpu().numpy(),
        torch.cat([s["exp_avg"].reshape(-1) for s in state]).cpu().numpy(),
        torch.cat([s["exp_avg_sq"].reshape(-1) for s in state]).cpu().numpy())))
    partial.replace(out)
    STATS.add("train_step_write", time.perf_counter() - t0)
    return {"policy_sum": policy * groups, "value_sum": value * groups, "loss": policy + coefficient * value,
            "selected": torch.cat(selected).tolist()}


def train(model: Model, header: dict, arrays: dict) -> dict:
    with model.lock:
        try:
            return train_held(model, header, arrays)
        except Exception:
            # The held state may already be stepped: drop it, so a retry
            # reloads the named container instead of stepping twice.
            model.states.pop(header["state"], None)
            raise


def train_held(model: Model, header: dict, arrays: dict) -> dict:
    """One update of the held ``header["state"]`` (under ``model.lock``)."""
    held = model.get(header["state"])
    net, config, opt = held.net, held.net.c, held.opt
    t0 = time.perf_counter()
    graphs = packed_graphs(arrays)
    rows, batch = header["rows"], header["groups"]
    t1 = time.perf_counter()
    masks = dropout_masks(graphs, rows, config, header["seed"])
    STATS.add("train_unpack", t1 - t0)
    STATS.add("train_masks", time.perf_counter() - t1)
    opt.zero_grad(set_to_none=True)
    policy_term = value_term = 0.0
    coefficient = header["value_coefficient"]
    for lo, hi in train_chunks(graphs):
        t0 = time.perf_counter()
        p = plan(graphs[lo:hi], config, model.device, masks[lo:hi])
        t1 = time.perf_counter()
        policy, value = gae_loss(net, p, rows[lo:hi], batch)
        (policy + coefficient * value).backward()
        policy_term, value_term = policy_term + policy.item(), value_term + value.item()
        STATS.add("train_plan", t1 - t0)
        STATS.add("train_backward", time.perf_counter() - t1)
    t0 = time.perf_counter()
    for group in opt.param_groups:
        group["lr"] = header["lr"]
    opt.step()
    state = opt.state[net.flat]
    held.step += 1
    raw = write_container(config, held.step, net.flat.detach().cpu().numpy(),
                          state["exp_avg"].cpu().numpy(), state["exp_avg_sq"].cpu().numpy())
    out = Path(header["container_out"])
    partial = out.with_name(out.name + ".partial")
    partial.write_bytes(raw)
    partial.replace(out)
    STATS.add("train_step_write", time.perf_counter() - t0)
    # The trained state replaces the one it came from (now stale).
    model.states.pop(header["state"])
    sha = hashlib.sha256(raw).hexdigest()
    model.put(sha, held)
    return {"state": sha, "policy_term": policy_term, "value_term": value_term,
            "loss": policy_term + coefficient * value_term}


def serve(path: str, device: str, max_batch: int, wait: float, stats: float | None = None) -> None:
    if stats:
        STATS.every = stats
        threading.Thread(target=STATS.run, daemon=True).start()
    model = Model(device)
    batcher = Batcher(model, max_batch, wait)
    batcher.start()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            reply = queue.Queue(maxsize=1)
            while True:
                try:
                    header, arrays = recv_message(self.request)
                except ConnectionError:
                    return
                try:
                    if header["op"] == "score":
                        put = time.perf_counter()
                        batcher.pending.put((header["state"], graph(arrays), reply, put))
                        answer = reply.get()
                        got = time.perf_counter()
                        STATS.add("reply_wait", got - put)
                        send_json(self.request, answer)
                        STATS.add("send", time.perf_counter() - got)
                    elif header["op"] == "score_batch":
                        answer = score_batch(model, header, arrays, max_batch)
                        sent = time.perf_counter()
                        send_json(self.request, answer)
                        STATS.add("send", time.perf_counter() - sent)
                    elif header["op"] in ("net8_load", "net8_score_batch", "net8_train"):
                        start = time.perf_counter()
                        if header["op"] == "net8_load":
                            answer = net8_load(model, header, arrays)
                        elif header["op"] == "net8_score_batch":
                            answer = net8_score_batch(model, header, arrays, max_batch)
                        else:
                            with model.lock:
                                answer = net8_train(model, header, arrays)
                            STATS.add("train", time.perf_counter() - start)
                        sent = time.perf_counter()
                        send_json(self.request, answer)
                        STATS.add("send", time.perf_counter() - sent)
                    elif header["op"] == "held":
                        send_json(self.request, {"held": model.held(header["state"])})
                    elif header["op"] == "load":
                        model.load(header["state"], arrays["container"].tobytes())
                        send_json(self.request, {"state": header["state"]})
                    elif header["op"] == "train":
                        start = time.perf_counter()
                        answer = train(model, header, arrays)
                        STATS.add("train", time.perf_counter() - start)
                        send_json(self.request, answer)
                    else:
                        send_json(self.request, {"error": f"unknown op {header['op']}"})
                except Exception as error:  # noqa: BLE001 - reported to the client
                    send_json(self.request, {"error": str(error)})

    class Server(socketserver.ThreadingUnixStreamServer):
        # Every collection thread connects at once; Linux refuses a connect
        # beyond the listen backlog (default 5) instead of waiting.
        request_queue_size = 1024

    Path(path).unlink(missing_ok=True)
    with Server(path, Handler) as server:
        server.daemon_threads = True
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-batch", type=int, default=256)
    parser.add_argument("--wait-us", type=int, default=300)
    parser.add_argument("--stats", type=float, help="log timings every this many seconds")
    args = parser.parse_args()
    serve(args.socket, args.device, args.max_batch, args.wait_us / 1e6, args.stats)


if __name__ == "__main__":
    main()

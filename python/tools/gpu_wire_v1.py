"""The wire format and shared training terms of the RT1 GPU servers
(``entities_gpu_v1/server.py`` for the entities net and net-8,
``entity_net_gpu_v1/gpu_server.py`` for the entity net): message framing
(a little-endian u32 header length, a JSON header, then the header's
arrays), the servers' timing windows, and the GAE and PPO loss terms.
"""
from __future__ import annotations

import json
import socket
import struct
import threading
import time
from collections import Counter

import numpy as np
import torch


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


def selected_terms(logits: torch.Tensor, ranges: list, groups: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's selected logit and its log-probability over the row's
    candidates ``logits[lo:hi]``."""
    # One segment log-softmax over every row's candidates (a loop per row
    # costs a kernel launch per row).
    device = logits.device
    sizes = torch.tensor([hi - lo for lo, hi in ranges], device=device)
    seg = torch.repeat_interleave(torch.arange(len(ranges), device=device), sizes)
    m = logits.new_full((len(ranges),), float("-inf")).scatter_reduce(0, seg, logits, "amax")
    lse = m + logits.new_zeros(len(ranges)).index_add(0, seg, (logits - m[seg]).exp()).log()
    chosen = torch.tensor([lo + g["selected"] for (lo, _), g in zip(ranges, groups)], device=device)
    return logits[chosen], logits[chosen] - lse


def value_term(values: torch.Tensor, groups: list[dict]) -> torch.Tensor:
    """The summed squared error of each decision's first row's value against its target."""
    first = torch.tensor([g["first"] for g in groups], device=values.device)
    target = torch.tensor([g["value_target"] for g in groups], device=values.device, dtype=values.dtype)
    return ((values - target) ** 2 * first).sum()


def gae_terms(logits: torch.Tensor, values: torch.Tensor, ranges: list, groups: list[dict],
              batch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The GAE loss terms (see ``gae_loss``) of one forward's outputs: each
    row's logits ``logits[lo:hi]`` and ``values[k]``. Also returns each row's
    (selected logit, its log-probability, value), detached."""
    logit, log_probability = selected_terms(logits, ranges, groups)
    advantage = torch.tensor([g["advantage"] for g in groups], device=logits.device, dtype=logits.dtype)
    policy = -(advantage * log_probability).sum()
    selected = torch.stack([logit, log_probability, values], 1).detach()
    return policy / batch, value_term(values, groups) / batch, selected


def ppo_terms(logits: torch.Tensor, values: torch.Tensor, ranges: list, groups: list[dict],
              behavior: torch.Tensor, clip: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The clipped-surrogate PPO sibling of ``gae_terms`` (the Burn trainer's
    ``dense_group_loss_ppo_v1``) over whole decisions: a decision is its rows
    from one ``first`` to the next, ``behavior`` its joint log-probability
    when played and ``r = exp(joint - behavior)``; the policy term is
    ``-min(r A, clamp(r, 1 - clip, 1 + clip) A)`` and the value term as
    ``gae_terms``'s, both averaged over the decisions. Also returns ``r``, detached."""
    _, log_probability = selected_terms(logits, ranges, groups)
    first = torch.tensor([g["first"] for g in groups], device=logits.device)
    decision = torch.cumsum(first, 0).long() - 1
    joint = log_probability.new_zeros(len(behavior)).index_add(0, decision, log_probability)
    advantage = torch.tensor([g["advantage"] for g in groups if g["first"]], device=logits.device,
                             dtype=logits.dtype)
    ratio = (joint - behavior).exp()
    policy = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).sum()
    return policy / len(behavior), value_term(values, groups) / len(behavior), ratio.detach()

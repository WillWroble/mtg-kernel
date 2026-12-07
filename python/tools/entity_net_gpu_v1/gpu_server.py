"""MageZero's entity net (``entity_net.py``) on the GPU for the RT1 trainer:
batched scoring for every collection thread, and the update's GAE loss and
Adam step.

    MAGEZERO_SRC=.../src/magezero python gpu_server.py --socket PATH [--device cuda]
        [--max-batch 256] [--stats SECONDS] [--logit-cap CAP] [--temperature T]
        [--ppo-clip CLIP [--minibatch 64] [--epochs 1]]

Framing as ``entities_gpu_v1/server.py`` (a little-endian u32 header length,
a JSON header, then the header's arrays). The kernel's checkpoint is a
container (``MAGIC`` + ``torch.save`` of the net, its vocabs and counts,
Adam's state and the step), its hex SHA-256 naming the state. Requests:
  held   {state}: {held}.
  load   {state} + ``container``: holds that state.
  init   {seed, out}: writes a fresh net's container to ``out``; {state}.
  score_batch {state} + packed states: {logits, values}, every state's
         candidate logits concatenated in order, one value per state.
  train  {state, out, lr, value_coefficient, batch, rows} + packed states
         (``rows[k]``: state k's ``selected`` candidate, ``advantage``,
         ``value_target``, ``first``): grows the vocabs by the ids these
         states take past MageZero's threshold, takes one Adam step on the
         GAE loss (each term divided by ``batch``), writes the next container
         to ``out`` and returns {state, policy_term, value_term, loss, leaf_rows,
         edge_rows, adam_step} (the container's Adam steps so far).
Packed states: ``ids``, ``values`` (per node), ``edge_child``, ``edge_parent``,
``edge_label`` (per edge, local), ``candidates`` (local nodes), int32 each,
with ``node_offsets``, ``edge_offsets``, ``candidate_offsets`` (int64, one
entry per state + 1) and ``decision_types`` (int32 per state).

``--logit-cap CAP`` bounds every policy logit, scored and trained, smoothly at
CAP (``CAP * tanh(logit / CAP)``, as ``entities_net_v1``'s ``logit_cap``);
0, the default, leaves MageZero's logits as they are. ``--temperature T``
divides the scored logits (after the cap) by T, so games sample at
temperature T (training is unchanged; for evaluations only).

``--ppo-clip CLIP`` (0, the default, is the one GAE Adam step above) makes a
train request EPOCHS passes (``--epochs``, default 1) of clipped-surrogate PPO (``gpu_wire_v1.ppo_terms``)
over its decisions: each decision's behavior log-probability is scored first
with the held weights, the ones that played the update's games, then each pass
shuffles the decisions afresh and every MINIBATCH (``--minibatch``, default 64)
whole decisions take one Adam step at the request's ``lr``; the advantages
and value targets are the request's (GAE, as the A2C step's).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import io
import os
import socketserver
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

import entity_net as mz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_wire_v1 import STATS, gae_terms, ppo_terms, recv_message, selected_terms, send_json  # noqa: E402

MAGIC = b"MTGMZ1\0\0"
# A training forward takes states until either budget would be exceeded
# (XGRAPH_TRAIN_NODES, XGRAPH_TRAIN_PAIRS): bigger chunks take the same step
# in fewer, larger passes, within the GPU's memory.
TRAIN_NODES = int(os.environ.get("XGRAPH_TRAIN_NODES", 60_000))
TRAIN_PAIRS = int(os.environ.get("XGRAPH_TRAIN_PAIRS", 1_000_000))
LOGIT_CAP = 0.0  # --logit-cap
DUMP_DIR = Path(".")  # where a scoring batch that runs out of memory saves its largest state
TEMPERATURE = 1.0  # --temperature
PPO_CLIP = 0.0  # --ppo-clip
MINIBATCH = 64  # --minibatch
EPOCHS = 1  # --epochs
# XGRAPH_NODE_CACHE=SLOTS: scoring reads local-pass outputs of nodes seen before from a node cache per held
# state (entity_net.down_keys); 0, the default, computes every node.
NODE_CACHE = int(os.environ.get("XGRAPH_NODE_CACHE", 0))


def packed_states(arrays: dict) -> list[dict]:
    o = {k: arrays[k + "_offsets"].astype(np.int64) for k in ("node", "edge", "candidate")}
    states = []
    for k in range(len(o["node"]) - 1):
        n, e, c = (slice(*o[name][k:k + 2]) for name in ("node", "edge", "candidate"))
        states.append({"ids": arrays["ids"][n], "values": arrays["values"][n], "edge_child": arrays["edge_child"][e],
                       "edge_parent": arrays["edge_parent"][e], "edge_label": arrays["edge_label"][e],
                       "candidates": arrays["candidates"][c], "decision_type": int(arrays["decision_types"][k])})
    return states


class Held:
    """A loaded state: the net, its Adam optimizer and step."""

    def __init__(self, raw: bytes, device: str):
        if raw[:len(MAGIC)] != MAGIC:
            raise ValueError("not a MageZero container")
        # On the CPU first: the vocabs go to numpy; the net and Adam then copy to the device.
        saved = torch.load(io.BytesIO(raw[len(MAGIC):]), map_location="cpu", weights_only=False)
        self.net = mz.MageZeroNet(device)
        self.net.load_state_dict(saved["net"])
        self.step = saved["step"]
        self.opt = self.optimizer(saved["adam"])
        self.cache = None

    def node_cache(self):
        """This state's node cache (NODE_CACHE slots), made on first use; None when off."""
        if NODE_CACHE and self.cache is None:
            self.cache = mz.mz_cache.NodeCache(self.net.net, self.net.device, NODE_CACHE)
        return self.cache

    def optimizer(self, state: dict | None) -> torch.optim.Adam:
        opt = torch.optim.Adam(self.net.net.parameters(), betas=(0.9, 0.999), eps=1e-8)
        if state is not None:
            opt.load_state_dict(state)
        return opt

    def moments(self) -> dict:
        """Adam's state of each parameter, by name: taken before a table
        grows, since growing replaces the table's tensor."""
        return {name: self.opt.state.get(p) for name, p in self.net.net.named_parameters()}

    def regrow_optimizer(self, by_name: dict) -> None:
        """After an embedding table grew (a new tensor), Adam keeps every
        parameter's moments (``by_name``, taken before the growth) and the
        table's existing rows'; the new rows start from zero moments, as a
        fresh row would."""
        self.opt = self.optimizer(None)
        for name, p in self.net.net.named_parameters():
            moments = by_name.get(name)
            if moments is None:
                continue
            state = {"step": moments["step"]}
            for key in ("exp_avg", "exp_avg_sq"):
                grown = torch.zeros_like(p)
                grown[:moments[key].shape[0]] = moments[key]
                state[key] = grown
            self.opt.state[p] = state

    def container(self) -> bytes:
        buf = io.BytesIO()
        torch.save({"net": self.net.state_dict(), "adam": self.opt.state_dict(), "step": self.step}, buf)
        return MAGIC + buf.getvalue()


def fresh_container(seed: int, device: str) -> bytes:
    net = mz.MageZeroNet(device, seed)
    buf = io.BytesIO()
    torch.save({"net": net.state_dict(), "adam": None, "step": 0}, buf)
    return MAGIC + buf.getvalue()


class Model:
    """Held states by SHA-256 (the last few)."""

    def __init__(self, device: str, capacity: int = 8):
        self.device, self.capacity, self.lock, self.states = device, capacity, threading.Lock(), {}

    def load(self, sha: str, raw: bytes) -> None:
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("container does not match its state")
        self.put(sha, Held(raw, self.device))

    def put(self, sha: str, held: Held) -> None:
        self.states.pop(sha, None)
        self.states[sha] = held
        while len(self.states) > self.capacity:
            self.states.pop(next(iter(self.states)))

    def get(self, sha: str) -> Held:
        if sha not in self.states:
            raise KeyError(f"server does not hold state {sha}")
        return self.states[sha]


def chunks(states: list[dict]) -> list[tuple[int, int]]:
    out, lo, nodes, pairs = [], 0, 0, 0
    for k, s in enumerate(states):
        n = len(s["ids"])
        w = 1 + int(np.count_nonzero(mz.mz_dataset.node_types(np.asarray(s["ids"], np.int64)) != mz.NodeType.LEAF))
        if k > lo and (nodes + n > TRAIN_NODES or pairs + w * w > TRAIN_PAIRS):
            out.append((lo, k))
            lo, nodes, pairs = k, 0, 0
        nodes, pairs = nodes + n, pairs + w * w
    if lo < len(states):
        out.append((lo, len(states)))
    return out


def outputs(net: mz.MageZeroNet, states: list[dict], cache=None, d=None):
    """The states' (logits, ranges, values); ``d``: the states already through ``mz.prepare``."""
    d = mz.prepare(states) if d is None else d
    out = net.forward(d, cache)
    logits, ranges = net.logits(d, [s["decision_type"] for s in states], out)
    if LOGIT_CAP:
        logits = LOGIT_CAP * torch.tanh(logits / LOGIT_CAP)
    return logits, ranges, out[3]


def score_batch(model: Model, header: dict, arrays: dict, max_batch: int) -> dict:
    states = packed_states(arrays)
    logits, values = [], []
    for lo in range(0, len(states), max_batch):
        part = states[lo:lo + max_batch]
        STATS.batch(len(part))
        with model.lock, torch.no_grad():
            held = model.get(header["state"])
            held.net.net.eval()
            t0 = time.perf_counter()
            try:
                l, _, v = outputs(held.net, part, held.node_cache())
            except torch.OutOfMemoryError:
                dump_largest(part)
                raise
            l, v = (l / TEMPERATURE).float().cpu(), v.float().cpu()
        STATS.add("forward", time.perf_counter() - t0)
        logits += l.tolist()
        values += v.tolist()
    return {"logits": logits, "values": values}


def dump_largest(states: list[dict]) -> None:
    """Saves the state with the most internal nodes (the global attention's tokens) of a batch that ran out
    of memory, with every state's count, next to the socket: oom-state-TIME.npz."""
    internal = [int((mz.mz_dataset.node_types(np.asarray(s["ids"], np.int64)) != mz.NodeType.LEAF).sum()) for s in states]
    big = states[int(np.argmax(internal))]
    out = DUMP_DIR / f"oom-state-{int(time.time())}.npz"
    np.savez(out, internal_counts=np.array(internal), **{k: np.asarray(v) for k, v in big.items()})
    print(f"oom: {len(states)} states, internal nodes max {max(internal)}, median {int(np.median(internal))}; "
          f"largest saved to {out}", flush=True)


def train(model: Model, header: dict, arrays: dict) -> dict:
    with model.lock:
        try:
            return train_held(model, header, arrays)
        except Exception:
            model.states.pop(header["state"], None)  # possibly stepped: a retry reloads the named container
            raise
        finally:
            release_memory()


def release_memory() -> None:
    """Returns an update's freed memory to the system (a whole-block update
    holds every state of its 1,620 games) and logs the process's resident size."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass  # not glibc
    with open("/proc/self/statm") as statm:
        resident = int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    print(f"train: resident {resident / 2**30:.1f} GiB", flush=True)


def train_held(model: Model, header: dict, arrays: dict) -> dict:
    held = model.get(header["state"])
    states, rows, batch = packed_states(arrays), header["rows"], header["batch"]
    t0 = time.perf_counter()
    moments = held.moments()
    # Each chunk prepared once, for the counts and its forward (preparing the whole batch at once costs
    # more than linearly: half a 320-game update's step).
    spans = chunks(states)
    parts = [mz.prepare(states[lo:hi]) for lo, hi in spans]
    behavior = behavior_log_probs(held, states, rows, spans, parts) if PPO_CLIP else None  # the vocab as played
    if held.net.count(mz.merged(parts)):
        held.regrow_optimizer(moments)
    held.net.net.train()
    coefficient = header["value_coefficient"]
    for group in held.opt.param_groups:
        group["lr"] = header["lr"]
    if PPO_CLIP:
        parts = None  # the whole update's prepared chunks: PPO prepares each minibatch itself
        policy_term, value_term = ppo_steps(held, states, rows, behavior, coefficient)
    else:
        held.opt.zero_grad(set_to_none=True)
        policy_term = value_term = 0.0
        for (lo, hi), d in zip(spans, parts):
            logits, ranges, values = outputs(held.net, states[lo:hi], d=d)
            policy, value, _ = gae_terms(logits.float(), values.float(), ranges, rows[lo:hi], batch)
            (policy + coefficient * value).backward()
            policy_term, value_term = policy_term + policy.item(), value_term + value.item()
        held.opt.step()
        held.step += 1
    held.cache = None  # the outputs it holds are the old weights'
    raw = held.container()
    out = Path(header["out"])
    partial = out.with_name(out.name + ".partial")
    partial.write_bytes(raw)
    partial.replace(out)
    STATS.add("train", time.perf_counter() - t0)
    model.states.pop(header["state"])
    sha = hashlib.sha256(raw).hexdigest()
    model.put(sha, held)
    return {"state": sha, "policy_term": policy_term, "value_term": value_term,
            "loss": policy_term + coefficient * value_term,
            "leaf_rows": len(held.net.vocab), "edge_rows": len(held.net.edge_vocab), "adam_step": held.step}


def behavior_log_probs(held: Held, states: list[dict], rows: list[dict], spans: list, parts: list) -> torch.Tensor:
    """Each decision's joint log-probability of its selected candidates under
    the held weights, as scored in play (evaluation mode): the behavior policy
    of an update whose games these weights played."""
    held.net.net.eval()
    log_probability = []
    with torch.no_grad():
        for (lo, hi), d in zip(spans, parts):
            logits, ranges, _ = outputs(held.net, states[lo:hi], d=d)
            log_probability.append(selected_terms(logits.float(), ranges, rows[lo:hi])[1])
    log_probability = torch.cat(log_probability)
    first = torch.tensor([r["first"] for r in rows], device=log_probability.device)
    decision = torch.cumsum(first, 0).long() - 1
    return log_probability.new_zeros(int(first.sum())).index_add(0, decision, log_probability)


def ppo_steps(held: Held, states: list[dict], rows: list[dict], behavior: torch.Tensor,
              coefficient: float) -> tuple[float, float]:
    """EPOCHS passes of PPO over the update's decisions, each shuffled (seeded
    by the held step), MINIBATCH whole decisions per Adam step: the mean policy
    and value terms over the decisions and passes."""
    starts = [k for k, r in enumerate(rows) if r["first"]] + [len(rows)]
    # Each pass batches its own shuffle: no minibatch spans two passes.
    batches = [order[at:at + MINIBATCH] for e in range(EPOCHS)
               for order in [torch.randperm(len(behavior), generator=torch.Generator().manual_seed(held.step + e)).tolist()]
               for at in range(0, len(order), MINIBATCH)]
    policy_term = value_term = clipped = 0.0
    for picked in batches:
        index = [k for g in picked for k in range(starts[g], starts[g + 1])]
        logits, ranges, values = outputs(held.net, [states[k] for k in index])
        policy, value, ratio = ppo_terms(logits.float(), values.float(), ranges, [rows[k] for k in index],
                                         behavior[picked], PPO_CLIP)
        held.opt.zero_grad(set_to_none=True)
        (policy + coefficient * value).backward()
        held.opt.step()
        held.step += 1
        policy_term += policy.item() * len(picked)
        value_term += value.item() * len(picked)
        clipped += ((ratio - 1).abs() > PPO_CLIP).sum().item()
    n = len(behavior) * EPOCHS
    print(f"ppo: {len(batches)} steps over {len(behavior)} decisions x {EPOCHS}, clip fraction {clipped / n:.4f}",
          flush=True)
    return policy_term / n, value_term / n


def serve(path: str, device: str, max_batch: int, stats: float | None = None) -> None:
    global DUMP_DIR
    DUMP_DIR = Path(path).parent
    model = Model(device)
    if stats:
        STATS.every = stats
        threading.Thread(target=STATS.run, daemon=True).start()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            while True:
                try:
                    header, arrays = recv_message(self.request)
                except ConnectionError:
                    return
                try:
                    op = header["op"]
                    if op == "held":
                        reply = {"held": header["state"] in model.states}
                    elif op == "load":
                        with model.lock:
                            model.load(header["state"], arrays["container"].tobytes())
                        reply = {"state": header["state"]}
                    elif op == "init":
                        raw = fresh_container(header["seed"], device)
                        out = Path(header["out"])
                        partial = out.with_name(out.name + ".partial")
                        partial.write_bytes(raw)
                        partial.replace(out)
                        reply = {"state": hashlib.sha256(raw).hexdigest()}
                    elif op == "score_batch":
                        reply = score_batch(model, header, arrays, max_batch)
                    elif op == "train":
                        reply = train(model, header, arrays)
                    else:
                        raise ValueError(f"unknown op {op!r}")
                except Exception as e:  # the client gets the error; the server keeps serving
                    reply = {"error": f"{type(e).__name__}: {e}"}
                send_json(self.request, reply)

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        request_queue_size = 1024

    Path(path).unlink(missing_ok=True)
    with Server(path, Handler) as server:
        print(f"magezero server on {path} ({device}, MageZero {mz.MAGEZERO_COMMIT}, logit cap {LOGIT_CAP}, temperature {TEMPERATURE})", flush=True)
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-batch", type=int, default=256)
    parser.add_argument("--stats", type=float)
    parser.add_argument("--logit-cap", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--ppo-clip", type=float, default=0.0)
    parser.add_argument("--minibatch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.minibatch < 1:
        parser.error("--epochs and --minibatch must be at least 1")
    global LOGIT_CAP, TEMPERATURE, PPO_CLIP, MINIBATCH, EPOCHS
    LOGIT_CAP, TEMPERATURE, PPO_CLIP, MINIBATCH, EPOCHS = (args.logit_cap, args.temperature, args.ppo_clip,
                                                           args.minibatch, args.epochs)
    if not TEMPERATURE > 0:
        raise SystemExit(f"the temperature must be positive, not {TEMPERATURE}")
    if not (0 <= PPO_CLIP < 1 and MINIBATCH > 0):
        raise SystemExit(f"--ppo-clip must be in [0, 1) and --minibatch positive, not {PPO_CLIP} and {MINIBATCH}")
    serve(args.socket, args.device, args.max_batch, args.stats)


if __name__ == "__main__":
    main()

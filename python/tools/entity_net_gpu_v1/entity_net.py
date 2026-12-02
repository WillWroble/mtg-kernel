"""Will Wroble's MageZero entity net, run from MageZero's own code: the
kernel's XMage-encoder port (``xmage_graph_v1``) sends each decision's graph
as ``LabeledStateWriter`` writes it, and this module prepares and scores it
exactly as MageZero trains: ``dataset.node_types``, ``hide_opponent_hand``,
``flatten_zones("entities")``, ``map_ids``, then ``model.NetGraph``.

MageZero is imported from a checkout of ``WillWroble/magezero`` at
``MAGEZERO_COMMIT`` (``MAGEZERO_SRC`` points at its ``src/magezero``).

A state is a dict of int arrays: ``ids``, ``values`` (per node),
``edge_child``, ``edge_parent``, ``edge_label`` (per edge, local indices),
``candidates`` (the policy's candidate nodes, in the kernel's action order;
none for CHOOSE_USE) and ``decision_type`` (``ActionEncoder.ActionType``
ordinal).
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

MAGEZERO_COMMIT = "ee6876b"
sys.path.insert(0, os.environ.get("MAGEZERO_SRC", "/workspace/magezero/src/magezero"))
import dataset as mz_dataset  # noqa: E402
import model as mz_model  # noqa: E402
import cache as mz_cache  # noqa: E402
import vocab as mz_vocab  # noqa: E402

NodeType = mz_model.NodeType
# ActionEncoder.ActionType ordinals (MageZero's ActionType lists only the ones with heads).
PRIORITY, CHOOSE_NUM, CHOOSE_TARGET, MAKE_CHOICE, CHOOSE_USE = 0, 1, 3, 4, 5
# The choose decisions XMage gives no head score their options (ability
# nodes) with the priority head (Will, 2026-12-01).
PRIORITY_HEAD = (PRIORITY, MAKE_CHOICE, CHOOSE_NUM)

# P2-1 (``v4-dd-players-legal-noname-h5-d128-sv20-es002-ld02-cos-s1``) with
# flat_zones "entities", leaf dropout 0.1 (Will, 2026-12-01).
ARCH = dict(d_model=128, n_heads=4, d_ff=256, dropout=0.0, n_passes=2, global_layers=2, local="sequential",
            global_tokens="internal", directions=["down", "down"], pointers="down", policy_domain="legal",
            value_token="players", value_loss="mse", value_encoding="scaled", embed_std=0.02, leaf_dropout=0.1,
            flat_zones="entities")
# train.py --drop-player-names: the player names never get a row.
DROPPED = set(int(i) for i in (mz_vocab.feature_id("PlayerA"), mz_vocab.feature_id("PlayerB")))
# An id gets a row once it has occurred in more than this many training
# states (vocab.kept_feature_ids, k=10), counted over every update so far.
KEEP_AFTER = 10
# Scoring batches up to this many states build NetGraph's plan (index work full
# of GPU syncs) on the CPU, as MageZero's server does (its CPU_PLAN_MAX);
# training always builds it on the device (its leaf dropout draws there).
CPU_PLAN_MAX = int(os.environ.get("XGRAPH_CPU_PLAN_MAX", 32))


def concat(states: list[dict]) -> SimpleNamespace:
    """The states as one batch, in ``H5Graphs``' layout (edges and candidates local to their state).
    Node types are the states' own when given (prepared states), else ``dataset.node_types``."""
    count = lambda key: np.array([len(s[key]) for s in states], np.int64)
    offsets = lambda key: np.concatenate([[0], np.cumsum(count(key))])
    cat = lambda key, dtype: np.concatenate([np.asarray(s[key], dtype) for s in states]) if states \
        else np.empty(0, dtype)
    ids = cat("ids", np.int64)
    node_type = cat("node_type", np.int8) if is_prepared(states) else mz_dataset.node_types(ids)
    return SimpleNamespace(N=len(states), ids=ids, values=cat("values", np.int64),
                           node_type=node_type, offsets=offsets("ids"),
                           edge_child=cat("edge_child", np.int64), edge_parent=cat("edge_parent", np.int64),
                           edge_label=cat("edge_label", np.int64), edge_offsets=offsets("edge_child"),
                           cand_node=cat("candidates", np.int64), cand_offsets=offsets("candidates"))


def is_prepared(states: list[dict]) -> bool:
    """Whether the states come preprocessed (with ``node_type``): the kernel's
    port of ``prepare`` (``xmage_graph_v1::prepare_v1``, checked against it by
    scripts/xmage_graph_prepare_parity_v1.py)."""
    return bool(states) and "node_type" in states[0]


def batch(states: list[dict]) -> SimpleNamespace:
    """The states as NetGraph's batch: prepared states as they are, raw ones through ``prepare``."""
    return concat(states) if is_prepared(states) else prepare(states)


def prepare(states: list[dict]) -> SimpleNamespace:
    """MageZero's preprocessing of a batch: the opponent's hand hidden, then
    the "entities" flattening, candidates following their nodes."""
    d = concat(states)
    with contextlib.redirect_stdout(io.StringIO()):  # both print a summary per call
        mz_dataset.H5Graphs.hide_opponent_hand(d)
    *arrays, offsets, edge_offsets, keep = mz_dataset.flatten_zones(
        d.ids, d.values, d.node_type, d.edge_child, d.edge_parent, d.edge_label, d.offsets, d.edge_offsets,
        ARCH["flat_zones"])
    d.ids, d.values, d.node_type, d.edge_child, d.edge_parent, d.edge_label = arrays
    # Candidates follow their nodes (H5Graphs.flatten_zones does the same).
    cand_state = mz_dataset.states_of(d.cand_offsets)
    cand = d.cand_node + d.offsets[cand_state]
    if not keep[cand].all():
        raise ValueError("a policy candidate was flattened away")
    d.cand_node = (np.cumsum(keep) - 1)[cand] - offsets[cand_state]
    d.offsets, d.edge_offsets = offsets, edge_offsets
    return d


def merged(parts: list[SimpleNamespace]) -> SimpleNamespace:
    """Prepared batches as one, for ``MageZeroNet.count``: their nodes' ids and types, edge labels and
    offsets, in order. Preprocessing is per state, so this equals preparing all their states at once."""
    def shifted(key):
        base = np.cumsum([0] + [p.__dict__[key][-1] for p in parts[:-1]])
        return np.concatenate([[0]] + [p.__dict__[key][1:] + b for p, b in zip(parts, base)])

    cat = lambda key: np.concatenate([p.__dict__[key] for p in parts])
    return SimpleNamespace(ids=cat("ids"), node_type=cat("node_type"), edge_label=cat("edge_label"),
                           offsets=shifted("offsets"), edge_offsets=shifted("edge_offsets"))


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64's finalizer, elementwise on uint64."""
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def down_keys(ids, values, node_type, plan, passes: int) -> np.ndarray:
    """Each node's key (int64) for NetGraph's top-down local passes, replaying their data flow on hashes: a
    leaf is its id and value; an internal node starts as its type, and each stage of each pass mixes in the keys
    its tokens hold at that point (its leaves and parents, with their edge labels), as the forward does. Equal
    keys give equal local-pass outputs, so siblings and the rest of the state never enter a node's key."""
    u = lambda a: np.asarray(a, np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        k = np.where(node_type == NodeType.LEAF, _mix(_mix(u(ids)) ^ u(values)), _mix(u(node_type) + np.uint64(1 << 40)))
        for _ in range(passes):
            for _, nodes, c, lbl, seg in plan.down_stages:
                nodes, c, lbl, seg = (x.numpy() for x in (nodes, c, lbl, seg))
                agg = np.zeros(len(nodes), np.uint64)
                np.add.at(agg, seg, _mix(k[c] ^ _mix(u(lbl) + np.uint64(1 << 41))))
                k[nodes] = _mix(k[nodes] ^ _mix(agg))
    return k.view(np.int64)


def cached_plan(plan, slot: torch.Tensor, compute: torch.Tensor):
    """``plan`` (built on the CPU, without a cache) with its top-down stages split as NetGraph's forward reads
    them with a node cache: each stage computes only its ``compute`` nodes (writing their slots) and reads the
    rest from their slots."""
    stages = []
    for name, nodes, c, lbl, seg in plan.down_stages:
        keep = compute[nodes]
        tokens = keep[seg]
        at = torch.cumsum(keep.long(), 0) - 1
        run, rest = nodes[keep], nodes[~keep]
        stages.append((name, run, c[tokens], lbl[tokens], at[seg[tokens]], slot[run], rest, slot[rest]))
    return plan._replace(down_stages=stages)


class MageZeroNet:
    """NetGraph with its leaf and edge-label vocabs and their state counts."""

    def __init__(self, device: str, seed: int = 0):
        torch.manual_seed(seed)
        self.device = device
        self.net = mz_model.build_model(**ARCH).to(device)
        self.vocab = mz_vocab.FeatureVocab(feature_hash_bins=mz_model.GLOBAL_MAX)
        self.edge_vocab = mz_vocab.FeatureVocab(feature_hash_bins=mz_model.GLOBAL_MAX)
        self.leaf_counts: dict[int, int] = {}
        self.label_counts: dict[int, int] = {}
        # value_token "players" finds the own player by its IsDecisionPlayer leaf: it needs a row from the start.
        self.grow([mz_vocab.feature_id("IsDecisionPlayer")], [])

    def grow(self, leaves, labels) -> None:
        """Appends ids to the vocabs, their rows drawn as train.prepare_vocab draws them."""
        arch, d = self.net.arch, self.net.arch["d_model"]
        std, seed = arch["embed_std"], arch.get("embed_seed", 0)
        for vocab, ids, table, extra in ((self.vocab, leaves, "embedding", 0),
                                         (self.edge_vocab, labels, "edge_embedding", 1)):
            before = len(vocab)
            if vocab.extend(ids):
                self.net.resize_embedding(len(vocab) + extra, std * mz_vocab.initial_rows(vocab.ids[before:], d, seed),
                                          table)
        arch["decision_row"] = int(self.vocab.lookup([mz_vocab.feature_id("IsDecisionPlayer")])[0])

    def count(self, d: SimpleNamespace) -> bool:
        """Counts the states each leaf id and edge label occurs in, and grows
        the vocabs by those past ``KEEP_AFTER``. True if a table grew."""
        before = len(self.vocab), len(self.edge_vocab)
        grown = []
        for ids, offsets, counts, keep in ((d.ids, d.offsets, self.leaf_counts, d.node_type == NodeType.LEAF),
                                           (d.edge_label, d.edge_offsets, self.label_counts, None)):
            present, n = mz_vocab.feature_state_counts(ids, offsets, keep)
            for i, c in zip(present.tolist(), n.tolist()):
                counts[i] = counts.get(i, 0) + c
            grown.append([i for i in present.tolist() if counts[i] > KEEP_AFTER and i not in DROPPED])
        self.grow(*grown)
        return (len(self.vocab), len(self.edge_vocab)) != before

    def forward(self, d: SimpleNamespace, cache: "mz_cache.NodeCache | None" = None):
        """NetGraph's outputs on a prepared batch: (priority, target) per node, use logits per state, value.
        With ``cache`` (scoring only), the local passes run only on nodes whose key (``down_keys``) it lacks."""
        node_row, edge_row = mz_dataset.map_ids(d.ids, d.node_type, d.edge_label, self.vocab, self.edge_vocab)
        node_row[np.isin(d.ids, list(DROPPED)) & (d.node_type == NodeType.LEAF)] = -1
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.int64))
        state = mz_dataset.states_of(d.edge_offsets)
        g = mz_model.Graphs(t(d.node_type), t(node_row), t(d.values), t(d.offsets), t(d.edge_child + d.offsets[state]),
                            t(d.edge_parent + d.offsets[state]), t(edge_row))
        if cache is not None:
            plan = self.net.plan(g)
            slot, compute = cache.lookup(d.node_type, down_keys(d.ids, d.values, d.node_type, plan, len(self.net.local_layers)))
            try:
                out = self.net(g.to(self.device), cached_plan(plan, slot, compute).to(self.device), cache.table)
            except Exception:
                cache.clear()  # the lookup's new slots were not written
                raise
            return out[:4]
        on_cpu = not torch.is_grad_enabled() and d.N <= CPU_PLAN_MAX
        plan = self.net.plan(g).to(self.device) if on_cpu else None
        priority, target, use, value = self.net(g.to(self.device), plan)[:4]
        return priority, target, use, value

    def logits(self, d: SimpleNamespace, decision_types, outputs) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Each state's candidate logits, concatenated (its range in the result),
        from the head of its decision type: priority for PRIORITY and the
        choose decisions (options as ability nodes), target for CHOOSE_TARGET,
        the use head (false, true) for CHOOSE_USE."""
        priority, target, use, _ = outputs
        parts, ranges, at = [], [], 0
        for k, kind in enumerate(decision_types):
            if kind == CHOOSE_USE:
                part = use[k]
            else:
                lo, hi = d.cand_offsets[k], d.cand_offsets[k + 1]
                nodes = torch.from_numpy(d.cand_node[lo:hi] + d.offsets[k]).to(priority.device)
                part = (priority if kind in PRIORITY_HEAD else target)[nodes]
            parts.append(part)
            ranges.append((at, at + len(part)))
            at += len(part)
        return torch.cat(parts), ranges

    def state_dict(self) -> dict:
        return {"magezero_commit": MAGEZERO_COMMIT, "arch": dict(self.net.arch), "model": self.net.state_dict(),
                "feature_vocab": self.vocab.state_dict(), "edge_vocab": self.edge_vocab.state_dict(),
                "leaf_counts": self.leaf_counts, "label_counts": self.label_counts}

    def load_state_dict(self, s: dict) -> None:
        if s["magezero_commit"] != MAGEZERO_COMMIT:
            raise ValueError(f"checkpoint from MageZero {s['magezero_commit']}, this is {MAGEZERO_COMMIT}")
        self.vocab = mz_vocab.FeatureVocab.from_state_dict(s["feature_vocab"])
        self.edge_vocab = mz_vocab.FeatureVocab.from_state_dict(s["edge_vocab"])
        self.leaf_counts, self.label_counts = dict(s["leaf_counts"]), dict(s["label_counts"])
        self.net.resize_embedding(len(self.vocab))
        self.net.resize_embedding(len(self.edge_vocab) + 1, name="edge_embedding")
        self.net.load_state_dict(s["model"])
        self.net.arch.update(s["arch"])

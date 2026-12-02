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
    """MageZero's preprocessing of a batch of raw states: the opponent's hand
    hidden, then the "entities" flattening, candidates following their nodes."""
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


def unbatch(d: SimpleNamespace) -> list[dict]:
    """A prepared batch split back into prepared states (with ``node_type``)."""
    states = []
    for k in range(d.N):
        n, e, c = (slice(o[k], o[k + 1]) for o in (d.offsets, d.edge_offsets, d.cand_offsets))
        states.append({"ids": d.ids[n], "values": d.values[n], "node_type": d.node_type[n],
                       "edge_child": d.edge_child[e], "edge_parent": d.edge_parent[e], "edge_label": d.edge_label[e],
                       "candidates": d.cand_node[c]})
    return states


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

    def forward(self, d: SimpleNamespace):
        """NetGraph's outputs on a prepared batch: (priority, target) per node, use logits per state, value."""
        node_row, edge_row = mz_dataset.map_ids(d.ids, d.node_type, d.edge_label, self.vocab, self.edge_vocab)
        node_row[np.isin(d.ids, list(DROPPED)) & (d.node_type == NodeType.LEAF)] = -1
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.int64))
        state = mz_dataset.states_of(d.edge_offsets)
        g = mz_model.Graphs(t(d.node_type), t(node_row), t(d.values), t(d.offsets), t(d.edge_child + d.offsets[state]),
                            t(d.edge_parent + d.offsets[state]), t(edge_row)).to(self.device)
        priority, target, use, value = self.net(g)[:4]
        return priority, target, use, value

    def logits(self, d: SimpleNamespace, decision_types, outputs) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Each state's candidate logits, concatenated (its range in the result),
        from the head of its decision type: priority for PRIORITY and the
        choose decisions (options as ability nodes), target for CHOOSE_TARGET,
        the use head (false, true) for CHOOSE_USE."""
        priority, target, use, _ = outputs
        kinds = np.asarray(decision_types)
        is_use = kinds == CHOOSE_USE
        width = np.where(is_use, 2, np.diff(d.cand_offsets))
        start = np.concatenate([[0], np.cumsum(width)])
        # the node candidates (a CHOOSE_USE state's are ignored) and where each logit goes in the result
        cand_state = mz_dataset.states_of(d.cand_offsets)
        j = np.flatnonzero(~is_use[cand_state])
        s = cand_state[j]
        node_at = start[s] + j - d.cand_offsets[s]
        use_at = (start[:-1][is_use, None] + np.arange(2)).ravel()
        device = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.int64)).to(priority.device)
        nodes, head = device(d.cand_node[j] + d.offsets[s]), device(np.isin(kinds[s], PRIORITY_HEAD)).bool()
        values = torch.cat([torch.where(head, priority[nodes], target[nodes]), use[device(np.flatnonzero(is_use))].ravel()])
        logits = values[device(np.argsort(np.concatenate([node_at, use_at])))]
        return logits, list(zip(start[:-1].tolist(), start[1:].tolist()))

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

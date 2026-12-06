"""net-8 (``kernel-policy-value-net-8``, Rust ``native_policy_value_net_v1``)
batched for the GPU server: ``mtg_kernel_rl.model.KernelPolicyValueNet``'s
modules, parameter order and arithmetic, over many decisions in one forward.

A decision is a dict of numpy arrays in the FlatV4 decision tensor's layout
(``NativeFlatDecisionTensorV2``): ``state`` [219], ``object_features``
[O, 98], ``object_card_ids`` [O], ``object_groups`` [O] (< 20),
``edge_features`` [E, 41], ``edge_source_indices`` / ``edge_target_indices``
[E], ``action_features`` [A, 195], ``action_ref_features`` [R, 25],
``action_ref_action_indices`` / ``action_ref_node_indices`` [R]. The flat
parameter vector is the Rust order (torch ``named_parameters``, Linear
weights [out, in]).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mtg_kernel_rl.model import KernelPolicyValueNet, ModelConfig  # noqa: E402

FIELDS = (("state", "<f4"), ("object_features", "<f4"), ("object_card_ids", "<i8"), ("object_groups", "<i8"),
          ("edge_features", "<f4"), ("edge_source_indices", "<i8"), ("edge_target_indices", "<i8"),
          ("action_features", "<f4"), ("action_ref_features", "<f4"), ("action_ref_action_indices", "<i8"),
          ("action_ref_node_indices", "<i8"))
WIDTHS = {"state": 219, "object_features": 98, "edge_features": 41, "action_features": 195,
          "action_ref_features": 25}


@dataclass
class Batch:
    """Decisions packed: rows concatenated, indices offset to the batch."""
    state: torch.Tensor
    object_features: torch.Tensor
    object_card_ids: torch.Tensor
    group_slots: torch.Tensor        # decision * 20 + group, per object
    edge_features: torch.Tensor
    edge_source: torch.Tensor
    edge_target: torch.Tensor
    action_features: torch.Tensor
    action_decision: torch.Tensor    # decision of each action
    ref_features: torch.Tensor
    ref_action: torch.Tensor
    ref_node: torch.Tensor
    ranges: list                     # each decision's logit range
    count: int


COUNTS = ("objects", "edges", "actions", "refs")


def packed(decisions: list[dict]) -> dict:
    """Decisions as the server's packed request: each field concatenated,
    and per-decision ``objects``, ``edges``, ``actions`` and ``refs``."""
    arrays = {k: np.concatenate([np.asarray(d[k], dtype).reshape(-1) for d in decisions]) for k, dtype in FIELDS}
    for name, key in zip(COUNTS, ("object_card_ids", "edge_source_indices", "action_features", "action_ref_node_indices")):
        arrays[name] = np.array([len(d[key]) for d in decisions], np.int64)
    return arrays


def batch(arrays: dict, device) -> Batch:
    """The packed decisions as one forward's input, indices offset to the batch."""
    n = {k: np.asarray(arrays[k], np.int64) for k in COUNTS}
    count = len(n["objects"])
    base = {k: np.cumsum(v) - v for k, v in n.items()}
    decision_of_object = np.repeat(np.arange(count), n["objects"])
    edge_offset = np.repeat(base["objects"], n["edges"])
    ref_obj, ref_act = np.repeat(base["objects"], n["refs"]), np.repeat(base["actions"], n["refs"])
    ranges = list(zip(base["actions"].tolist(), (base["actions"] + n["actions"]).tolist()))
    t = lambda x, dtype=torch.long: torch.tensor(x, dtype=dtype, device=device)
    rows = lambda k: np.asarray(arrays[k], np.float32).reshape(-1, WIDTHS[k])
    ints = lambda k: np.asarray(arrays[k], np.int64)
    f32 = torch.float32
    return Batch(
        state=t(rows("state"), f32), object_features=t(rows("object_features"), f32),
        object_card_ids=t(ints("object_card_ids")),
        group_slots=t(decision_of_object * 20 + ints("object_groups")),
        edge_features=t(rows("edge_features"), f32),
        edge_source=t(ints("edge_source_indices") + edge_offset), edge_target=t(ints("edge_target_indices") + edge_offset),
        action_features=t(rows("action_features"), f32),
        action_decision=t(np.repeat(np.arange(count), n["actions"])),
        ref_features=t(rows("action_ref_features"), f32),
        ref_action=t(ints("action_ref_action_indices") + ref_act), ref_node=t(ints("action_ref_node_indices") + ref_obj),
        ranges=ranges, count=count)


def pack(decisions: list[dict], device) -> Batch:
    return batch(packed(decisions), device)


def select(arrays: dict, lo: int, hi: int) -> dict:
    """Decisions [lo, hi) of packed ``arrays``, packed alone."""
    return take(arrays, range(lo, hi))


def take(arrays: dict, index) -> dict:
    """Decisions ``index`` of packed ``arrays``, in that order, packed alone."""
    index = list(index)
    n = {k: np.asarray(arrays[k], np.int64) for k in COUNTS}
    ends = {k: np.concatenate([[0], np.cumsum(v)]) for k, v in n.items()}
    gather = lambda a, bounds, w: np.concatenate(
        [a[0:0]] + [a[int(bounds[k]) * w:int(bounds[k + 1]) * w] for k in index])
    part = {"state": gather(arrays["state"], np.arange(len(n["objects"]) + 1), 219)}
    for key, count, width in (("object_features", "objects", 98), ("object_card_ids", "objects", 1),
                              ("object_groups", "objects", 1), ("edge_features", "edges", 41),
                              ("edge_source_indices", "edges", 1), ("edge_target_indices", "edges", 1),
                              ("action_features", "actions", 195), ("action_ref_features", "refs", 25),
                              ("action_ref_action_indices", "refs", 1), ("action_ref_node_indices", "refs", 1)):
        part[key] = gather(arrays[key], ends[count], width)
    for k in COUNTS:
        part[k] = n[k][index]
    return part


class Net8(KernelPolicyValueNet):
    """net-8 with a batched forward; ``flat`` loads a Rust-ordered vector."""

    def __init__(self, flat: torch.Tensor | None = None):
        super().__init__(ModelConfig(), configure_runtime=False)
        if flat is not None:
            self.load_flat(flat)

    def load_flat(self, flat: torch.Tensor) -> None:
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(flat[offset:offset + p.numel()].view_as(p))
                offset += p.numel()
        if offset != flat.numel():
            raise ValueError(f"net-8 has {offset} parameters, not {flat.numel()}")

    def flat(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self.parameters()])

    def forward_batch(self, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits of every action in order, one value per decision)."""
        obj = self.object_encoder(torch.cat([b.object_features, self.card_embedding(b.object_card_ids)], -1))
        pooled_edges = torch.zeros_like(obj)
        if b.edge_features.shape[0]:
            h = self.edge_encoder(torch.cat([b.edge_features, obj[b.edge_source], obj[b.edge_target]], -1))
            pooled_edges = pooled_edges.index_add(0, b.edge_source, h).index_add(0, b.edge_target, h)
        obj_h = self.node_update(torch.cat([obj, pooled_edges], -1))
        hidden = self.config.hidden_dim
        groups = obj_h.new_zeros(b.count * self.config.object_group_count, hidden).index_add(0, b.group_slots, obj_h)
        state_h = self.state_encoder(torch.cat([b.state, groups.view(b.count, -1)], -1))
        refs = obj_h.new_zeros(b.action_features.shape[0], hidden)
        if b.ref_features.shape[0]:
            refs = refs.index_add(0, b.ref_action,
                                  self.action_ref_encoder(torch.cat([b.ref_features, obj_h[b.ref_node]], -1)))
        act_h = self.action_encoder(torch.cat([b.action_features, refs], -1))
        logits = self.scorer(torch.cat([state_h[b.action_decision], act_h], -1)).squeeze(-1)
        return logits, self.value_head(state_h).squeeze(-1)

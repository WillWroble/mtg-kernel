"""MageZero's entities net in PyTorch, on the GPU: the same model as the
Rust ``entities_net_v1`` (same flat parameter vector in its ``LayoutV1``
order, so states convert both ways), batched over many decision graphs.

A batch is a list of graphs in ``EntityGraphV1``'s form (``node_type``,
``leaf_row``, ``leaf_value``, ``edges`` as (child, parent, label) rows,
``candidates``), packed into one graph whose components only meet in the
per-graph global attention and heads, as the Rust forward packs them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT, PLAYER, ZONE, STACK_OBJECT, PERMANENT, CARD, ABILITY, LEAF = range(8)
NODE_TYPES = 8
LOCAL_TYPES = (ROOT, PLAYER, STACK_OBJECT, PERMANENT, CARD, ABILITY)


@dataclass(frozen=True)
class Config:
    d_model: int
    heads: int
    ffn: int
    passes: int
    global_layers: int
    head_hidden: int
    leaf_vocab: int
    edge_vocab: int
    decision_row: int
    embed_std: float
    leaf_dropout: float
    # Policy logits are cap * tanh(logit / cap); 0 is none (the Rust
    # ConfigV1::logit_cap, container version 2).
    logit_cap: float = 0.0


class Layout:
    """Offsets into the flat parameter vector, in the Rust ``LayoutV1::of`` order."""

    def __init__(self, c: Config):
        self.len = 0
        d = c.d_model
        take = self._take
        self.leaf = take(c.leaf_vocab * d)
        self.edge = take(c.edge_vocab * d)
        self.node_type = take(NODE_TYPES * d)
        self.value_vector = take(d)
        self.cls = take(d)
        self.local = [[self._block(c) for _ in LOCAL_TYPES] for _ in range(c.passes)]
        self.global_ = [self._block(c) for _ in range(c.global_layers)]
        self.final_norm = (take(d), take(d))
        self.policy = (self._linear(d, c.head_hidden), self._linear(c.head_hidden, 1))
        self.value = (self._linear(d, c.head_hidden), self._linear(c.head_hidden, 1))

    def _take(self, n: int) -> int:
        self.len += n
        return self.len - n

    def _linear(self, i: int, o: int):
        return (self._take(o * i), self._take(o), i, o)

    def _block(self, c: Config) -> dict:
        d, take = c.d_model, self._take
        norm1 = (take(d), take(d))
        qw, kw, vw = take(d * d), take(d * d), take(d * d)
        qb, kb, vb = take(d), take(d), take(d)
        return {"norm1": norm1, "q": (qw, qb, d, d), "k": (kw, kb, d, d), "v": (vw, vb, d, d),
                "out": self._linear(d, d), "norm2": (take(d), take(d)),
                "ff1": self._linear(d, c.ffn), "ff2": self._linear(c.ffn, d)}


@dataclass
class Plan:
    """A packed batch's index structure: everything but the parameters."""
    node_type: torch.Tensor
    leaf_row: torch.Tensor
    leaf_value: torch.Tensor
    leaves: torch.Tensor          # visible leaf nodes
    stages: list                  # per LOCAL_TYPES: (nodes, token src, token label, query pos, key pos) or None
    internal: torch.Tensor        # internal nodes, in node order
    graph_of_internal: torch.Tensor
    global_pairs: tuple           # (query row, key row) within each graph, rows = [CLS x G, internal]
    candidates: torch.Tensor      # rows of the global output
    ranges: list                  # each graph's logit range
    players: torch.Tensor         # rows of the global output, two per graph
    signs: torch.Tensor           # +1 for the deciding player
    count: int


def plan(graphs: list[dict], c: Config, device, visible: list[np.ndarray] | None = None) -> Plan:
    """Packs ``graphs`` (each with numpy arrays) as the Rust ``pack`` and
    ``forward`` do. ``visible``: per graph, each node's leaf visibility (leaf
    dropout); None means every leaf is visible."""
    count = len(graphs)
    sizes = np.array([len(g["node_type"]) for g in graphs])
    base = np.cumsum(sizes) - sizes
    t = np.concatenate([np.asarray(g["node_type"], np.int64) for g in graphs])
    rows = np.concatenate([np.asarray(g["leaf_row"], np.int64) for g in graphs])
    values = np.concatenate([np.asarray(g["leaf_value"], np.float32) for g in graphs])
    edge_lists = [np.asarray(g["edges"], np.int64).reshape(-1, 3) for g in graphs]
    cand_lists = [np.asarray(g["candidates"], np.int64) for g in graphs]
    e = np.concatenate(edge_lists)
    e[:, :2] += np.repeat(base, [len(x) for x in edge_lists])[:, None]
    cand_counts = np.array([len(x) for x in cand_lists])
    cand = np.concatenate(cand_lists) + np.repeat(base, cand_counts)
    first = np.cumsum(cand_counts) - cand_counts
    ranges = list(zip(first.tolist(), (first + cand_counts).tolist()))
    gof = np.repeat(np.arange(count), sizes)
    # A node is the deciding player's if a decision-row leaf hangs off it.
    own = np.zeros(len(t), bool)
    is_dec = (t[e[:, 0]] == LEAF) & (rows[e[:, 0]] == c.decision_row)
    own[e[is_dec, 1]] = True
    vis = (t == LEAF) if visible is None else (np.concatenate(visible) & (t == LEAF))
    child, parent, label = e[:, 0], e[:, 1], e[:, 2]

    stages = []
    for ty in LOCAL_TYPES:
        nodes = np.flatnonzero(t == ty)
        if not len(nodes):
            stages.append(None)
            continue
        pos = np.full(len(t), -1)
        pos[nodes] = np.arange(len(nodes))
        is_parent_token = (t[child] != LEAF) & (pos[child] >= 0)
        is_leaf_token = (t[child] == LEAF) & vis[child] & (pos[parent] >= 0)
        src = np.concatenate([parent[is_parent_token], child[is_leaf_token]])
        lbl = np.concatenate([label[is_parent_token], label[is_leaf_token]])
        owner = np.concatenate([pos[child[is_parent_token]], pos[parent[is_leaf_token]]])
        n = len(nodes)
        q = np.concatenate([np.arange(n), owner])          # each node attends to itself, then its tokens
        kpos = np.concatenate([np.arange(n), n + np.arange(len(src))])
        stages.append(tuple(torch.as_tensor(x, device=device) for x in (nodes, src, lbl, q, kpos)))

    internal = np.flatnonzero(t != LEAF)
    slot = np.full(len(t), -1)
    slot[internal] = count + np.arange(len(internal))
    # Each graph's members, in order: its CLS row, then its internal nodes'
    # rows; every ordered pair of one graph's members, row-major.
    width = 1 + np.bincount(gof[internal], minlength=count)
    start = np.cumsum(width) - width
    members = np.empty(width.sum(), np.int64)
    members[start] = np.arange(count)
    is_cls = np.zeros(len(members), bool)
    is_cls[start] = True
    members[~is_cls] = slot[internal]
    # The pairs (millions in a large batch) are expanded on the device.
    as_t = lambda x, dtype=torch.long: torch.as_tensor(x, dtype=dtype, device=device)
    width, start, members = as_t(width), as_t(start), as_t(members)
    pairs = width * width
    group = torch.repeat_interleave(torch.arange(count, device=device), pairs)
    offset = torch.arange(len(group), device=device) - torch.repeat_interleave(torch.cumsum(pairs, 0) - pairs, pairs)
    gq = members[start[group] + torch.div(offset, width[group], rounding_mode="floor")]
    gk = members[start[group] + offset % width[group]]
    players = np.flatnonzero(t == PLAYER)
    return Plan(as_t(t), as_t(rows), as_t(values, torch.float32), as_t(np.flatnonzero(vis)), stages,
                as_t(internal), as_t(gof[internal]), (gq, gk), as_t(slot[cand]), ranges,
                as_t(slot[players]), as_t(np.where(own[players], 1.0, -1.0), torch.float32), count)


def segment_softmax(scores: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of ``scores`` [P, H] over the pairs sharing a query ``seg``."""
    index = seg.unsqueeze(1).expand_as(scores)
    m = scores.new_full((n, scores.shape[1]), float("-inf")).scatter_reduce(0, index, scores, "amax")
    e = (scores - m[seg]).exp()
    return e / scores.new_zeros((n, scores.shape[1])).index_add(0, seg, e)[seg]


class EntitiesNet(nn.Module):
    def __init__(self, c: Config, values: torch.Tensor | None = None):
        super().__init__()
        self.c, self.lay = c, Layout(c)
        self.flat = nn.Parameter(torch.zeros(self.lay.len) if values is None else values.clone())
        if self.flat.numel() != self.lay.len:
            raise ValueError(f"entities net expects {self.lay.len} parameters, got {self.flat.numel()}")

    def _v(self, off: int, *shape: int) -> torch.Tensor:
        return self.flat[off:off + math.prod(shape)].view(*shape)

    def _linear(self, x: torch.Tensor, lin) -> torch.Tensor:
        w, b, i, o = lin
        return F.linear(x, self._v(w, o, i), self._v(b, o))

    def _norm(self, x: torch.Tensor, n) -> torch.Tensor:
        d = self.c.d_model
        return F.layer_norm(x, (d,), self._v(n[0], d), self._v(n[1], d), 1e-5)

    def _block(self, b: dict, x: torch.Tensor, tokens: torch.Tensor | None, q_of: torch.Tensor,
               k_of: torch.Tensor) -> torch.Tensor:
        """A pre-norm layer: queries ``x``; keys and values over ``[x, tokens]``
        rows ``k_of``, pair p attending from query ``q_of[p]``."""
        h, d = self.c.heads, self.c.d_model
        dh = d // h
        xn = self._norm(x, b["norm1"])
        kv_in = xn if tokens is None else torch.cat([xn, self._norm(tokens, b["norm1"])])
        q = self._linear(xn, b["q"]).view(-1, h, dh)
        k = self._linear(kv_in, b["k"]).view(-1, h, dh)
        v = self._linear(kv_in, b["v"]).view(-1, h, dh)
        scores = (q[q_of] * k[k_of]).sum(-1) / math.sqrt(dh)
        attn = segment_softmax(scores, q_of, len(x))
        out = x.new_zeros(len(x), h, dh).index_add(0, q_of, attn.unsqueeze(-1) * v[k_of])
        x = x + self._linear(out.view(-1, d), b["out"])
        return x + self._linear(F.gelu(self._linear(self._norm(x, b["norm2"]), b["ff1"])), b["ff2"])

    def forward(self, p: Plan):
        """Per-graph logits (a flat tensor; ``p.ranges`` splits it) and values [G]."""
        c, lay, d = self.c, self.lay, self.c.d_model
        h = self._v(lay.node_type, NODE_TYPES, d)[p.node_type]
        leaf = self._v(lay.leaf, c.leaf_vocab, d)[p.leaf_row[p.leaves]] + \
            p.leaf_value[p.leaves].unsqueeze(1) * self._v(lay.value_vector, d)
        h = h.index_add(0, p.leaves, leaf)
        edge = self._v(lay.edge, c.edge_vocab, d)
        for pass_ in range(c.passes):
            for s, stage in enumerate(p.stages):
                if stage is None:
                    continue
                nodes, src, lbl, q_of, k_of = stage
                tokens = h[src] + edge[lbl] if len(src) else None
                h = h.index_copy(0, nodes, self._block(lay.local[pass_][s], h[nodes], tokens, q_of, k_of))
        x = torch.cat([self._v(lay.cls, d).expand(p.count, d), h[p.internal]])
        for b in lay.global_:
            x = self._block(b, x, None, *p.global_pairs)
        z = self._norm(x, lay.final_norm)
        logits = self._linear(F.relu(self._linear(z[p.candidates], lay.policy[0])), lay.policy[1]).squeeze(-1)
        if c.logit_cap > 0:
            logits = c.logit_cap * torch.tanh(logits / c.logit_cap)
        score = self._linear(F.relu(self._linear(z[p.players], lay.value[0])), lay.value[1]).squeeze(-1)
        values = torch.tanh((score * p.signs).view(p.count, 2).sum(1))
        return logits, values


def gae_loss(net: EntitiesNet, p: Plan, groups: list[dict], batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The RT1 GAE loss terms of one forward's graphs (the Rust
    ``gae_loss_gradient``): ``groups[k]`` gives graph k's ``selected`` action,
    ``advantage``, ``value_target`` and whether it is its group's ``first``
    substep. Returns (policy term, value term), each divided by the whole
    update's ``batch`` group count, so parts add up; the loss is
    ``policy + value_coefficient * value``."""
    logits, values = net(p)
    policy, value, _ = gae_terms(logits, values, p.ranges, groups, batch)
    return policy, value


def gae_terms(logits: torch.Tensor, values: torch.Tensor, ranges: list, groups: list[dict],
              batch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The GAE loss terms (see ``gae_loss``) of one forward's outputs: each
    row's logits ``logits[lo:hi]`` and ``values[k]``. Also returns each row's
    (selected logit, its log-probability, value), detached."""
    # One segment log-softmax over every row's candidates (a loop per row
    # costs a kernel launch per row).
    device = logits.device
    sizes = torch.tensor([hi - lo for lo, hi in ranges], device=device)
    seg = torch.repeat_interleave(torch.arange(len(ranges), device=device), sizes)
    m = logits.new_full((len(ranges),), float("-inf")).scatter_reduce(0, seg, logits, "amax")
    lse = m + logits.new_zeros(len(ranges)).index_add(0, seg, (logits - m[seg]).exp()).log()
    chosen = torch.tensor([lo + g["selected"] for (lo, _), g in zip(ranges, groups)], device=device)
    log_probability = logits[chosen] - lse
    advantage = torch.tensor([g["advantage"] for g in groups], device=device, dtype=logits.dtype)
    policy = -(advantage * log_probability).sum()
    first = torch.tensor([g["first"] for g in groups], device=device)
    target = torch.tensor([g["value_target"] for g in groups], device=device, dtype=values.dtype)
    value = ((values - target) ** 2 * first).sum()
    selected = torch.stack([logits[chosen], log_probability, values], 1).detach()
    return policy / batch, value / batch, selected

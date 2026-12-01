"""Checks ``entity_net.py`` on hand-built states shaped as XMage's
StateEncoder writes them (addNode / addFeature semantics): MageZero's
preprocessing runs, the opponent's hand is cut, flattening keeps every
candidate, each decision type reads its own head, and vocab growth follows
the state counts.

    MAGEZERO_SRC=.../magezero/src/magezero python magezero_check.py [--device cuda]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import entity_net as mz

fid = mz.mz_vocab.feature_id


class Builder:
    """StateEncoder's node map: typed nodes keyed by entity, leaves shared by name (numbers by name@value)."""

    def __init__(self):
        self.nodes, self.children = {"root": (0, 0)}, {"root": {}}

    def node(self, kind: str, name: str, key: str, parent: str, edge: str = "NONE") -> str:
        self.nodes[key] = (fid(kind), 0)
        self.children.setdefault(key, {})
        self.children[parent][key] = edge
        self.feature(name, key, "name")
        return key

    def feature(self, name: str, parent: str, edge: str = "NONE", value: int | None = None) -> None:
        key = name if value is None else f"{name}@{value}"
        self.nodes.setdefault(key, (fid(name), value or 0))
        self.children.setdefault(key, {})
        self.children[parent][key] = edge

    def state(self, candidates: list[str], decision_type: int) -> dict:
        order = sorted(self.nodes)
        index = {k: i for i, k in enumerate(order)}
        edges = [(index[c], index[p], fid(label)) for p, cs in self.children.items() for c, label in cs.items()]
        child, parent, label = (np.array(x, np.int64) for x in zip(*edges))
        return {"ids": np.array([self.nodes[k][0] for k in order]), "values": np.array([self.nodes[k][1] for k in order]),
                "edge_child": child, "edge_parent": parent, "edge_label": label,
                "candidates": np.array([index[c] for c in candidates], np.int64), "decision_type": decision_type}


def sample(decision: int) -> dict:
    b = Builder()
    b.feature("PRECOMBAT_MAIN", "root")
    b.node("CARD", "StopChoosing", "stop", "root")
    for p, name, me in (("pa", "PlayerA", True), ("pb", "PlayerB", False)):
        b.node("PLAYER", name, p, "root")
        if me:
            b.feature("IsDecisionPlayer", p)
        b.feature("LifeTotal", p, value=20 if me else 17)
        b.node("ABILITY", "PassAbility", "pass", p)
        hand, bf = b.node("ZONE", "Hand", p + "hand", p), b.node("ZONE", "Battlefield", p + "bf", p)
        card = b.node("CARD", "Lightning Bolt", p + "bolt", hand)
        b.node("ABILITY", "Lightning Bolt#spell", p + "bolt_cast", card)
        perm = b.node("PERMANENT", "Kird Ape", p + "ape", bf)
        b.feature("Tapped", perm)
        b.feature("Power", perm, value=2)
        b.node("ABILITY", "Kird Ape#static0", p + "ape_static", perm)
    if decision == mz.PRIORITY:
        return b.state(["pass", "pabolt_cast"], decision)
    if decision == mz.CHOOSE_TARGET:
        return b.state(["pbape", "pb", "stop"], decision)
    return b.state([], decision)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    net = mz.MageZeroNet(args.device, seed=0)
    kinds = [mz.PRIORITY, mz.CHOOSE_TARGET, mz.CHOOSE_USE]
    states = [sample(k) for k in kinds]
    d = mz.prepare(states)

    # 1. the opponent's hand card is gone, the decider's stays
    # (name leaves are shared, so count the CARD nodes: PlayerA's Bolt and StopChoosing, not PlayerB's Bolt)
    cards = np.bincount(mz.mz_dataset.states_of(d.offsets)[d.node_type == mz.NodeType.CARD], minlength=3)
    assert cards.tolist() == [2, 2, 2], cards
    # every state keeps its candidates, which point at the same kinds of nodes as sent
    for k in range(2):
        lo, hi = d.cand_offsets[k], d.cand_offsets[k + 1]
        assert hi - lo == len(states[k]["candidates"])
    t = d.node_type[d.cand_node[:2] + d.offsets[0]]
    assert (t == mz.NodeType.ABILITY).all(), t
    t = d.node_type[d.cand_node[2:5] + d.offsets[1]]
    assert list(t) == [mz.NodeType.PERMANENT, mz.NodeType.PLAYER, mz.NodeType.CARD], t
    # flattening removed the player zones
    assert not (d.node_type == mz.NodeType.ZONE).any(), "entities flattening keeps no player zone"
    print("preprocessing: hidden hand, flattened zones, candidates kept")

    # 2. heads: two priority logits, three target logits, two use logits; one value per state
    net.net.eval()
    with torch.no_grad():
        out = net.forward(d)
        logits, ranges = net.logits(d, [s["decision_type"] for s in states], out)
    assert ranges == [(0, 2), (2, 5), (5, 7)], ranges
    assert torch.isfinite(logits).all() and out[3].shape == (3,) and torch.isfinite(out[3]).all()
    assert torch.equal(logits[0:2], out[0][torch.tensor(d.cand_node[0:2] + d.offsets[0], device=out[0].device)])
    assert torch.equal(logits[5:7], out[2][2])
    print("heads: priority / target / use read per decision type; values", out[3].tolist())

    # 3. vocab growth: nothing before 11 states, then the leaves seen in them
    assert len(net.vocab) == 1
    for _ in range(4):  # 3 states per batch: 12 states after 4 batches
        net.count(d)
    assert fid("Tapped") in net.vocab.ids and fid("PlayerA") not in net.vocab.ids
    assert len(net.edge_vocab) > 0
    with torch.no_grad():
        out2 = net.forward(d)
    assert not torch.allclose(out2[3], out[3]), "rows for the known leaves changed nothing"
    print(f"vocab: {len(net.vocab)} leaf rows, {len(net.edge_vocab)} edge rows after 12 states; player names dropped")

    # 4. a checkpoint round-trips
    again = mz.MageZeroNet(args.device, seed=1)
    again.load_state_dict(net.state_dict())
    again.net.eval()
    with torch.no_grad():
        out3 = again.forward(d)
    assert torch.allclose(out3[3], out2[3]) and torch.allclose(out3[0][torch.isfinite(out3[0])],
                                                              out2[0][torch.isfinite(out2[0])])
    print("checkpoint: round trip reproduces the outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

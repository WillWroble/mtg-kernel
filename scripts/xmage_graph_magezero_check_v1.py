"""Load xmage_graph_samples_v1 JSON records into a LabeledStateWriter-layout HDF5 shard and run MageZero's
own preprocessing on it: dataset.node_types, H5Graphs.hide_opponent_hand, flatten_zones(mode="entities")."""
import glob
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, sys.argv[1])  # magezero src/magezero
from dataset import H5Graphs, node_types  # noqa: E402
from model import NodeType  # noqa: E402

records = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(sys.argv[2], "*.json")))]
out = sys.argv[3]
names = sorted(glob.glob(os.path.join(sys.argv[2], "*.json")))


def offsets(parts):
    return np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)


with h5py.File(out, "w") as f:
    for key in ("indices", "values", "edge_child", "edge_parent", "edge_label", "policy_node"):
        f[f"/{key}"] = np.concatenate([np.asarray(r[key], np.int32) for r in records])
    f["/policy_visits"] = np.ones(sum(len(r["policy_node"]) for r in records), np.int32)
    f["/offsets"] = offsets([r["indices"] for r in records])
    f["/edge_offsets"] = offsets([r["edge_child"] for r in records])
    f["/policy_offsets"] = offsets([r["policy_node"] for r in records])
    row = np.zeros((len(records), 6), np.float32)
    row[:, 3] = [r["action_type"] for r in records]
    f["/row"] = row
    f["/game_offsets"] = np.array([0, len(records)], np.int64)

for path, r in zip(names, records):
    t = node_types(np.asarray(r["indices"]))
    counts = {NodeType(int(k)).name: int(v) for k, v in zip(*np.unique(t, return_counts=True))}
    cand = sorted({NodeType(int(t[i])).name for i in r["policy_node"]})
    print(os.path.basename(path), "action_type", r["action_type"], counts, "candidate types", cand)

for mode in ("entities",):
    ds = H5Graphs(out, hide_opponent_hand=True, flat_zones=mode)
    print(f"H5Graphs(hide_opponent_hand=True, flat_zones={mode!r}): {len(ds)} states, {len(ds.ids)} nodes, "
          f"{len(ds.edge_child)} edges after preprocessing")
    for k in range(len(ds)):
        n = slice(ds.offsets[k], ds.offsets[k + 1])
        c = slice(ds.cand_offsets[k], ds.cand_offsets[k + 1])
        t = ds.node_type[n]
        types = {NodeType(int(x)).name: int(v) for x, v in zip(*np.unique(t, return_counts=True))}
        cand = [NodeType(int(t[i])).name for i in ds.cand_node[c]]
        print(" ", os.path.basename(names[k]), types, "candidates:", cand)

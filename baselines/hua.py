"""UHFBW graph adaptation. Keyed labels with attribute prototype alignment."""

import hashlib

import torch
from torch_geometric.data import Data

from baselines import common

# Public constant for deterministic benchmark labels.
BENCHMARK_SALT = b'pa2perturb-hua-key'


def hash_label(feats, num_classes):
    digest = hashlib.sha256(feats.cpu().numpy().tobytes() + BENCHMARK_SALT).digest()
    return int.from_bytes(digest[:4], 'big') % num_classes


def run(cfg):
    device, data, classes, dim, train, test = common.setup(cfg)
    ids = common.random_targets(train, cfg.total_select, device)
    prototypes = []
    for c in range(classes):
        group = train[data.y[train] == c]
        prototypes.append(data.x[group].mean(0) if len(group) else data.x[train].mean(0))
    expected = torch.tensor([hash_label(data.x[i], classes) for i in ids], device=device)
    x, y = data.x.clone(), data.y.clone()
    x[ids] = torch.stack(prototypes)[expected] + 0.01 * torch.randn_like(x[ids])
    y[ids] = expected
    protected = Data(x=x, edge_index=data.edge_index, y=y)
    return common.backdoor_result(cfg, data, classes, protected, protected, ids, expected)

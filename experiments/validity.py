"""Table XII. Models trained on genuinely distinct induced subgraphs."""

import time
from argparse import Namespace

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

from node_models import device_for
from pipeline import build_perturbation, evaluate_protection, load_data
from verification import seed_all


def balanced_halves(y, ids):
    """Stratify by class and alternate the extra node for odd-size classes."""
    left, right = [], []
    extra_left = True
    for label in y[ids].unique():
        group = ids[y[ids] == label]
        group = group[torch.randperm(len(group), device=ids.device)]
        cut = len(group) // 2
        if len(group) % 2:
            cut += int(extra_left)
            extra_left = not extra_left
        left.append(group[:cut])
        right.append(group[cut:])
    return torch.cat(left), torch.cat(right)


def induced(data, ids):
    edges, _ = subgraph(ids, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    return Data(x=data.x[ids], edge_index=edges, y=data.y[ids],
                train_mask=data.train_mask[ids], val_mask=data.val_mask[ids],
                test_mask=data.test_mask[ids])


def population_graphs(data):
    ids = torch.arange(data.num_nodes, device=data.x.device)
    a, b = balanced_halves(data.y, ids)
    half_a, _ = balanced_halves(data.y, a)
    _, half_b = balanced_halves(data.y, b)
    partial = torch.cat((half_a, half_b))
    return induced(data, a), induced(data, b), induced(data, partial)


def run(cfg):
    start = time.perf_counter()
    seed_all(cfg.seed)
    device = device_for(cfg)
    data, classes, dim = load_data(cfg, device)
    owner, independent, partial = population_graphs(data)
    local = Namespace(**{**vars(cfg), 'n_positive': cfg.n_per_pop, 'n_clean': cfg.n_per_pop})
    P = build_perturbation(local, device, source=(owner, classes, dim))
    result = evaluate_protection(local, P, extra_graphs={'independent': independent,
                                                        'partial': partial})
    for role, records in result['populations'].items():
        agreements = [r['agreement'] for r in records if r['agreement'] is not None]
        result['metric'][role + '_mean'] = float(np.mean(agreements)) if agreements else None
        result['metric'][role + '_sd'] = float(np.std(agreements, ddof=1)) if len(agreements) > 1 else None
        result['metric'][role + '_rate'] = float(np.mean([r['rate'] for r in records]))
    result['timing']['total'] = time.perf_counter() - start
    return result

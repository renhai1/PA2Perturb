"""PBBW adaptation. Recover an attribute watermark from its local loss landscape."""

import numpy as np
import torch
from torch_geometric.data import Data

from baselines import common
from node_models import evaluate_nodes, make_queries, query_predictions


def run(cfg):
    device, data, classes, dim, train, test = common.setup(cfg)
    ids = common.random_targets(train, cfg.total_select, device)
    delta = 0.1 * torch.randn(len(ids), dim, device=device)
    y = data.y.clone()
    y[ids] = common.TARGET_CLASS

    def graph_at(scale):
        x = data.x.clone()
        x[ids] += scale * delta
        return Data(x=x, edge_index=data.edge_index, y=y)

    protected = graph_at(1.0)
    queries = [make_queries(cfg, graph_at(scale), ids, None, None, data.num_nodes)
               for scale in (0.5, 1.0, 1.5)]

    def profile(model):
        probabilities = [query_predictions(model, q)[:, common.TARGET_CLASS] for q in queries]
        return -torch.stack(probabilities, dim=1).clamp_min(1e-12).log()

    def recovery(reference, suspect, idx):
        left, center, right = suspect[idx].T
        return np.mean(center < (left + right) / 2)

    return evaluate_nodes(cfg, device, data, protected, classes, train, test, profile,
                          scalar_score=recovery, scalar_threshold=cfg.asr_threshold)

"""GraphGuard data-use detection via a membership score on modified training rows."""

import numpy as np
import torch
from torch_geometric.data import Data

from baselines import common
from node_models import fit_service, make_queries, query_predictions, role_config


def run(cfg):
    device, data, classes, dim, train, test = common.setup(cfg)
    ids = common.random_targets(train, cfg.total_select, device)
    x = data.x.clone()
    perturbations = torch.randn_like(x[ids]) * 0.3
    x[ids] += perturbations
    protected = Data(x=x, edge_index=data.edge_index, y=data.y)
    if cfg.task != 'node':
        query_ids = common.random_targets(test, cfg.total_select, device)
        # Transfer the same membership probes to the induced test centers.
        query_x = x.clone()
        positions = torch.arange(len(query_ids), device=device) % len(perturbations)
        query_x[query_ids] += perturbations[positions]
        query = Data(x=query_x, edge_index=data.edge_index, y=data.y)
        return common.induced_result(cfg, data, classes, protected, query, query_ids)
    reference = fit_service(role_config(cfg, 'legal'), device, data, train, classes)
    queries = make_queries(cfg, protected, ids, None, None, data.num_nodes)
    clean = query_predictions(reference, queries).cpu().numpy()
    labels = data.y[ids].cpu().numpy()

    def loss_gap(legal, suspect, idx):
        clean_loss = -np.log(clean[idx, labels[idx]].clip(min=1e-12)).mean()
        loss = -np.log(suspect[idx, labels[idx]].clip(min=1e-12)).mean()
        return (clean_loss - loss) / (clean_loss + 1e-8)

    return common.score_result(cfg, data, classes, protected, protected, ids, loss_gap, 0.1)

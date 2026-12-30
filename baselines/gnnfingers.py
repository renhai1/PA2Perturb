"""GNNFingers. Learn a query and train a verifier on source and unrelated responses."""

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data

from baselines import common
from node_models import fit_service, make_queries, query_predictions, role_config
from sampling import SAMPLED, local_queries


def run(cfg):
    device, data, classes, dim, train, test = common.setup(cfg)
    local = role_config(cfg, 'legal')
    source = fit_service(local, device, data, train, classes)
    source.gnn.requires_grad_(False)
    source.cls.requires_grad_(False)
    ids = common.random_targets(test, cfg.total_select, device)
    delta = nn.Parameter(data.x.new_zeros(len(ids), dim))
    optimizer = torch.optim.Adam([delta], lr=1e-2)
    batches = (list(local_queries(data, ids, data.num_nodes, cfg.seed))
               if cfg.dataset in SAMPLED else None)
    for _ in range(100):
        optimizer.zero_grad()
        x = data.x.index_add(0, ids, delta)
        h = (torch.cat([source.gnn(x[nodes], edges)[centers]
                        for nodes, edges, centers, _, _ in batches])
             if batches else source.gnn(x, data.edge_index)[ids])
        F.cross_entropy(source.cls(h)[0], torch.zeros_like(ids)).backward()
        optimizer.step()
    query = Data(x=data.x.index_add(0, ids, delta.detach()), edge_index=data.edge_index, y=data.y)
    if cfg.task != 'node':
        return common.induced_result(cfg, data, classes, data, query, ids)
    queries = make_queries(cfg, query, ids, None, None, data.num_nodes)
    features = [query_predictions(source, queries)]
    labels = [1]
    for label in (1, 1, 0, 0, 0):
        subset = train if label else common.random_targets(train, len(train) // 2, device)
        model = fit_service(local, device, data, subset, classes)
        features.append(query_predictions(model, queries))
        labels.append(label)
    x = torch.stack(features)
    y = x.new_tensor(labels)
    verifier = nn.Sequential(nn.Linear(len(ids) * classes, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
    optimizer = torch.optim.Adam(verifier.parameters(), lr=1e-2)
    for _ in range(300):
        optimizer.zero_grad()
        inputs = x
        if cfg.n_trials > 1:
            mask = torch.rand((*x.shape[:2], 1), device=device) < cfg.trial_fraction
            inputs = x * mask
        F.binary_cross_entropy_with_logits(verifier(inputs.flatten(1)).flatten(), y).backward()
        optimizer.step()
    verifier.eval().requires_grad_(False)

    def score(reference, suspect, idx):
        response = torch.zeros_like(features[0])
        response[torch.as_tensor(idx, device=device)] = torch.as_tensor(suspect[idx], device=device)
        return verifier(response.flatten()).sigmoid().item()

    return common.score_result(cfg, data, classes, data, query, ids, score, 0.5)

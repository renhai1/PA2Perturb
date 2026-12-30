"""SPEAR (WWW 2025): structure-preserving graph backdoor attack.

Core mechanism reimplemented (official: github.com/yhDing/SPEAR, built on
UGBA): NO topology modification -- only node feature perturbations on
selected targets. Global feature importance (surrogate gradient magnitude)
selects perturbed dimensions; similarity + cluster-distance constraints keep
perturbed features near the original distribution; bi-level optimization as
in UGBA. Native ASR verification with the learned perturbation applied to
test-node features.
"""

from argparse import Namespace

import numpy as np
import torch
import torch.nn.functional as F

from torch_geometric.data import Data

from pipeline import train_surrogate, train_node_model
from sampling import Neighborhood, SAMPLED
from baselines import common, ugba

IMPORTANCE_K = 50
SPEAR_GAMMA = 1.0  # constraint weight calibrated for ASR/utility balance


def feature_importance(data, train_idx, gnn, cls, sampler, rng):
    if sampler is None:
        x = data.x.detach().requires_grad_(True)
        logits = cls(gnn(x, data.edge_index)[train_idx])[0]
        loss = F.cross_entropy(logits, data.y[train_idx], reduction='sum')
        gradients = torch.autograd.grad(loss, x)[0]
    else:
        gradients = torch.zeros_like(data.x)
        for batch in sampler.batches(train_idx, rng):
            x = data.x[batch.nodes].requires_grad_(True)
            logits = cls(gnn(x, batch.edges)[:batch.size])[0]
            labels = data.y[batch.nodes[:batch.size]]
            loss = F.cross_entropy(logits, labels, reduction='sum')
            gradients.index_add_(0, batch.nodes, torch.autograd.grad(loss, x)[0])
    importance = gradients.abs().sum(dim=0)
    mask = torch.zeros_like(importance)
    mask[importance.topk(min(IMPORTANCE_K, len(mask))).indices] = 1.0
    return mask


def run(cfg):
    device, data, num_classes, feature_dim, train_idx, test_idx = common.setup(cfg)
    sampler = Neighborhood(data.edge_index, data.num_nodes) if cfg.dataset in SAMPLED else None
    rng = np.random.default_rng(cfg.seed)
    gnn, head, logits_all, _, _ = train_surrogate(
        cfg, device, data, train_idx, test_idx, feature_dim, num_classes)
    mask = feature_importance(data, train_idx, gnn, head, sampler, rng)
    targets = ugba.select_targets(logits_all, data, train_idx, common.budget(cfg),
                                  device)
    gen = ugba.TriggerGen(feature_dim, 1).to(device)
    opt = torch.optim.Adam(gen.parameters(), lr=cfg.cis_lr)
    t_label = common.TARGET_CLASS
    centroid = data.x[train_idx[data.y[train_idx] == t_label]].mean(0)
    edges = data.edge_index
    adj = torch.sparse_coo_tensor(edges.flip(0), data.x.new_ones(edges.size(1)),
                                  (data.num_nodes, data.num_nodes))
    deg = torch.bincount(edges[1], minlength=data.num_nodes).clamp_min(1)
    context = (data.x + torch.sparse.mm(adj, data.x) / deg[:, None]) / 2
    inner_cfg = Namespace(**{**vars(cfg), 'epochs': ugba.INNER_EPOCHS})

    def poison(delta):
        xp = data.x.clone()
        xp[targets] = data.x[targets] + delta
        yp = data.y.clone()
        yp[targets] = t_label
        return Data(x=xp, edge_index=data.edge_index, y=yp)

    for r in range(ugba.ROUNDS):
        with torch.no_grad():
            delta = gen(context[targets]) * mask
        train_graph = poison(delta)
        victim_gnn, victim_cls = train_node_model(
            inner_cfg, device, feature_dim, num_classes, train_graph.x,
            data.edge_index, train_graph.y, train_idx)
        victim_gnn.requires_grad_(False)
        victim_cls.requires_grad_(False)
        opt.zero_grad()
        delta = gen(context[targets]) * mask
        pd = poison(delta)
        if sampler is None:
            h = victim_gnn(pd.x, pd.edge_index)[targets]
        else:
            batch = sampler.sample(targets, rng)
            h = victim_gnn(pd.x[batch.nodes], batch.edges)[:batch.size]
        l_atk = F.cross_entropy(victim_cls(h)[0], pd.y[targets])
        l_sim = (1 - F.cosine_similarity(pd.x[targets], data.x[targets],
                                         dim=1)).mean()
        l_clu = (pd.x[targets] - centroid).pow(2).sum(dim=1).mean()
        (l_atk + SPEAR_GAMMA * (l_sim + l_clu)).backward()
        opt.step()

    with torch.no_grad():
        delta = gen(context[targets]) * mask
    poisoned = poison(delta)
    queries = common.random_targets(test_idx, cfg.total_select, device)
    with torch.no_grad():
        delta_q = gen(context[queries]) * mask
    xq = data.x.clone()
    xq[queries] = data.x[queries] + delta_q
    query_data = Data(x=xq, edge_index=data.edge_index, y=data.y)
    return common.backdoor_result(cfg, data, num_classes, poisoned, query_data, queries)

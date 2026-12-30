"""PATFinger adaptation. Global query perturbation and one adaptive prompt."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data

from baselines import common
from node_models import device_for
from pipeline import prepare_targets
from sampling import Neighborhood, SAMPLED


def run(cfg):
    device = device_for(cfg)
    P = prepare_targets(cfg, device)
    data, hard = P.data, P.hard_nodes
    delta = nn.Parameter(data.x.new_zeros(1, P.feature_dim))
    prompt = nn.Parameter(data.x.new_ones(1, P.feature_dim))
    opt = torch.optim.Adam([delta, prompt], lr=cfg.prompt_lr)
    target = P.pseudo_labels[hard]
    labeled = P.train_idx
    means = []
    for c in range(P.num_classes):
        ids = labeled[data.y[labeled] == c]
        means.append(P.embeddings[ids].mean(0) if len(ids) else P.embeddings.mean(0))
    centroids = torch.stack(means)[target]

    sampler = Neighborhood(data.edge_index, data.num_nodes) if cfg.dataset in SAMPLED else None
    rng = np.random.default_rng(cfg.seed)

    def query_features(x):
        return (x + 0.04 * delta.tanh()) * prompt

    for _ in range(cfg.outer_epochs * cfg.n_inner):
        opt.zero_grad()
        if sampler is None:
            h = P.surrogate_gnn(query_features(data.x), data.edge_index)[hard]
        else:
            batch = sampler.sample(hard, rng)
            inputs = query_features(data.x[batch.nodes])
            h = P.surrogate_gnn(inputs, batch.edges)[:batch.size]
        logits = P.surrogate_cls(h)[0]
        pull = F.cosine_similarity(h, centroids, dim=1).mean()
        push = F.cosine_similarity(h, P.embeddings[hard], dim=1).mean()
        (F.cross_entropy(logits, target) + cfg.gamma * (push - pull)).backward()
        opt.step()

    query = Data(x=query_features(data.x).detach(), edge_index=data.edge_index, y=data.y)

    def consistency(reference, suspect, ids):
        return np.mean(reference[ids].argmax(1) == suspect[ids].argmax(1))

    # Only the audit query is modified. No perturbation enters downstream training.
    return common.score_result(cfg, data, P.num_classes, data, query, hard, consistency,
                               cfg.asr_threshold)

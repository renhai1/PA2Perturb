"""DW adaptation. Clean-label attributes, differentiable inner update, no prompt."""

import numpy as np
from scipy.stats import ttest_rel
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call
from torch_geometric.data import Data

from baselines import common
from node_models import device_for
from pipeline import prepare_targets


def run(cfg):
    device = device_for(cfg)
    P = prepare_targets(cfg, device)
    data, hard, train = P.data, P.hard_nodes, P.train_idx
    target = P.pseudo_labels[hard]
    delta = nn.Parameter(data.x.new_zeros(len(hard), P.feature_dim))
    optimizer = torch.optim.Adam([delta], lr=cfg.cis_lr)
    encoder, head = P.surrogate_gnn, P.surrogate_cls
    weights = [dict(module.named_parameters()) for module in (encoder, head)]

    def forward(x, params):
        h = functional_call(encoder, params[0], (x, data.edge_index))
        return functional_call(head, params[1], (h,))[0]

    for _ in range(cfg.outer_epochs):
        optimizer.zero_grad()
        shift = (16 / 255) * delta.tanh()
        x = data.x.index_add(0, hard, shift)
        # Truncate the hypergradient to the last clean-label inner training step.
        for step in range(cfg.n_inner):
            weights = [{k: v.detach().requires_grad_() for k, v in w.items()} for w in weights]
            last = step + 1 == cfg.n_inner
            logits = forward(x if last else x.detach(), weights)
            loss = F.cross_entropy(logits[train], data.y[train])
            params = [v for w in weights for v in w.values()]
            grads = iter(torch.autograd.grad(loss, params, create_graph=last))
            weights = [{k: v - cfg.train_lr * (next(grads) + cfg.weight_decay * v)
                        for k, v in w.items()} for w in weights]
        outer = F.cross_entropy(forward(x, weights)[hard], target) + cfg.gamma * shift.square().mean()
        delta.grad = torch.autograd.grad(outer, delta)[0]
        optimizer.step()

    with torch.no_grad():
        x = data.x.index_add(0, hard, (16 / 255) * delta.tanh())
        protected = Data(x=x, edge_index=data.edge_index, y=data.y)
        baseline = head(encoder(x, data.edge_index)[hard])[0].softmax(1)
        labels = target.cpu().numpy()
        clean_p = baseline[torch.arange(len(hard), device=device), target].cpu().numpy()

    def posterior_gain(reference, suspect, ids):
        prob = suspect[ids, labels[ids]]
        if len(ids) < 2 or np.allclose(prob, clean_p[ids]):
            return 0.0
        return 1.0 - ttest_rel(prob, clean_p[ids], alternative='greater').pvalue

    return common.score_result(cfg, data, P.num_classes, protected, protected, hard,
                               posterior_gain, 1 - cfg.alpha)

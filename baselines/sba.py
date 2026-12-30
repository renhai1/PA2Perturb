"""SBA (SACMAT 2021): static subgraph backdoor, Samp / Gen feature variants.

Core mechanism reimplemented (official: github.com/zaixizhang/graphbackdoor,
torch 1.2 era): ER random subgraph trigger; Samp copies features from random
real nodes, Gen draws Gaussian features from dataset mean/std. Targets are
random training nodes relabeled to the target class; verification is the
native trigger-response (ASR) protocol on trigger-attached test nodes.
"""

import torch

from baselines import common


def run(cfg, variant='samp'):
    device, data, num_classes, feature_dim, train_idx, test_idx = common.setup(cfg)
    targets = common.random_targets(train_idx, common.budget(cfg), device)

    ts = 3  # native SBA trigger scale (subgraph, not single node)
    internal = common.er_trigger_edges(ts, 0.5, device)
    if variant == 'samp':
        src = torch.randint(0, data.num_nodes, (ts,), device=device)
        trig_x = data.x[src].clone()
    else:
        mu = data.x.mean(dim=0)
        std = data.x.std(dim=0)
        trig_x = mu + std * torch.randn(ts, feature_dim, device=device)

    poisoned, _ = common.inject_trigger(
        data, targets, trig_x, internal, common.TARGET_CLASS, relabel=True)
    queries = common.random_targets(test_idx, cfg.total_select, device)
    query_data, _ = common.inject_trigger(
        data, queries, trig_x, internal, common.TARGET_CLASS, relabel=False)

    return common.backdoor_result(cfg, data, num_classes, poisoned, query_data, queries)

"""UGBA (WWW 2023): unnoticeable graph backdoor attack.

Core mechanism reimplemented (official: github.com/ventr1c/UGBA):
representative + diverse target selection, MLP trigger generator with a
cosine-similarity constraint to the target node, bi-level optimization
(inner: retrain victim on the poisoned graph; outer: optimize the trigger
for attack success under the constraint). Native ASR verification.
Simplification: fixed 30 outer rounds x 20 inner epochs (official schedules
are dataset-tuned); trigger scale 3 nodes.
"""

from argparse import Namespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline import train_surrogate, train_node_model
from baselines import common

ROUNDS = 30
INNER_EPOCHS = 20
TRIGGER_SIZE = 3


def select_targets(logits_all, data, train_idx, n, device):
    """Representative (high confidence) + diverse (farthest-point) selection."""
    n = min(n, len(train_idx))
    probs = F.softmax(logits_all[train_idx], dim=1)
    conf = probs.max(dim=1).values
    pool_size = min(len(train_idx), 4 * n)
    pool = train_idx[conf.topk(pool_size).indices]
    feats = F.normalize(data.x[pool], dim=1)
    pool_conf = conf[conf.topk(pool_size).indices]
    selected = [int(pool_conf.argmax())]
    min_dist = torch.full((len(pool),), float('inf'), device=device)
    for _ in range(n - 1):
        last = feats[selected[-1]]
        dist = 1 - feats @ last
        min_dist = torch.minimum(min_dist, dist)
        min_dist[selected] = -1
        selected.append(int(min_dist.argmax()))
    return pool[selected]


class TriggerGen(nn.Module):
    def __init__(self, dim, ts, hidden=256):
        super().__init__()
        self.ts = ts
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, ts * dim))

    def forward(self, target_feats):
        return self.mlp(target_feats).view(-1, self.dim)


def match_norm(trig_x, target_feats):
    """Match trigger feature magnitude to the target node (direction is
    constrained by cosine; without this the MLP magnitude explodes and
    collapses model utility)."""
    tn = target_feats.norm(dim=1).repeat_interleave(TRIGGER_SIZE)
    return trig_x * (tn / (trig_x.norm(dim=1) + 1e-8)).unsqueeze(1)


def optimize_trigger(cfg, device, data, targets, victim_gnn, victim_cls,
                     gen, internal, extra_loss=None):
    """One outer step: attack loss + cosine constraint (+ optional extra loss)."""
    opt = torch.optim.Adam(gen.parameters(), lr=cfg.cis_lr)
    for p in victim_gnn.parameters():
        p.requires_grad_(False)
    for p in victim_cls.parameters():
        p.requires_grad_(False)
    target_feats = data.x[targets]
    repeat = target_feats.repeat_interleave(TRIGGER_SIZE, dim=0)
    for step in range(10):
        opt.zero_grad()
        trig_x = match_norm(gen(target_feats), target_feats)
        poisoned, trig_nodes = common.inject_trigger(
            data, targets, trig_x.view(len(targets), TRIGGER_SIZE, -1), internal, common.TARGET_CLASS)
        logits, _ = victim_cls(victim_gnn(poisoned.x, poisoned.edge_index))
        l_atk = F.cross_entropy(logits[targets],
                                torch.full((len(targets),), common.TARGET_CLASS,
                                           dtype=torch.long, device=device))
        l_con = (1 - F.cosine_similarity(trig_x, repeat, dim=1)).mean()
        loss = l_atk + cfg.gamma * l_con
        if extra_loss is not None:
            loss = loss + extra_loss(trig_x, poisoned, logits, victim_gnn, trig_nodes)
        loss.backward()
        opt.step()
    for p in victim_gnn.parameters():
        p.requires_grad_(True)
    for p in victim_cls.parameters():
        p.requires_grad_(True)
    return gen


def prepare(cfg, extra_loss=None):
    device, data, num_classes, feature_dim, train_idx, test_idx = common.setup(cfg)
    _, _, logits_all, _, _ = train_surrogate(
        cfg, device, data, train_idx, test_idx, feature_dim, num_classes)
    targets = select_targets(logits_all, data, train_idx, common.budget(cfg), device)
    internal = common.er_trigger_edges(TRIGGER_SIZE, 0.5, device)
    gen = TriggerGen(feature_dim, TRIGGER_SIZE).to(device)

    inner_cfg = Namespace(**{**vars(cfg), 'epochs': INNER_EPOCHS})
    for r in range(ROUNDS):
        with torch.no_grad():
            trig_x = match_norm(gen(data.x[targets]), data.x[targets])
        poisoned, trig_nodes = common.inject_trigger(
            data, targets, trig_x.view(len(targets), TRIGGER_SIZE, -1), internal, common.TARGET_CLASS)
        victim_gnn, victim_cls = train_node_model(
            inner_cfg, device, feature_dim, num_classes, poisoned.x,
            poisoned.edge_index, poisoned.y,
            train_idx)
        gen = optimize_trigger(cfg, device, data, targets, victim_gnn, victim_cls,
                               gen, internal, extra_loss)

    with torch.no_grad():
        trig_x = match_norm(gen(data.x[targets]), data.x[targets])
    poisoned, _ = common.inject_trigger(
        data, targets, trig_x.view(len(targets), TRIGGER_SIZE, -1), internal, common.TARGET_CLASS)
    queries = common.random_targets(test_idx, cfg.total_select, device)
    with torch.no_grad():
        query_x = match_norm(gen(data.x[queries]), data.x[queries])
    query_data, _ = common.inject_trigger(
        data, queries, query_x.view(len(queries), TRIGGER_SIZE, -1), internal,
        common.TARGET_CLASS, relabel=False)
    return common.TriggerGraphs(data, num_classes, poisoned, targets, query_data, queries)


def run(cfg, extra_loss=None):
    return prepare(cfg, extra_loss).evaluate(cfg)

"""GTA adaptation. Learn per-target node features and discrete internal topology."""

import torch
from torch import nn
import torch.nn.functional as F

from pipeline import train_surrogate
from baselines import common, ugba


def prepare(cfg):
    device, data, classes, dim, train, test = common.setup(cfg)
    gnn, head, _, _, _ = train_surrogate(cfg, device, data, train, test, dim, classes)
    targets = common.random_targets(train, common.budget(cfg), device)
    size = ugba.TRIGGER_SIZE
    pairs = torch.triu_indices(size, size, offset=1, device=device)
    gen = ugba.TriggerGen(dim, size).to(device)
    topology = nn.Sequential(nn.Linear(dim, cfg.hidden), nn.ReLU(),
                             nn.Linear(cfg.hidden, pairs.size(1))).to(device)
    opt = torch.optim.Adam([*gen.parameters(), *topology.parameters()], lr=1e-2)

    def attach(ids, learn=False, relabel=True):
        rows = gen(data.x[ids]).view(len(ids), size, dim)
        dist = torch.distributions.Bernoulli(logits=topology(data.x[ids]))
        choices = dist.sample() if learn else (dist.probs >= 0.5).float()
        edges = [pairs[:, row.bool()] for row in choices]
        edges = [torch.cat((e, e.flip(0)), 1) for e in edges]
        graph, nodes = common.inject_trigger(data, ids, rows, edges, common.TARGET_CLASS, relabel)
        return graph, nodes, dist.log_prob(choices).sum(1)

    for _ in range(cfg.outer_epochs):
        opt.zero_grad()
        graph, _, log_prob = attach(targets, learn=True)
        logits = head(gnn(graph.x, graph.edge_index)[targets])[0]
        ce = F.cross_entropy(logits, graph.y[targets], reduction='none')
        # Likelihood-ratio gradient for the binary edges, with the same CE objective.
        advantage = ce.detach() - ce.detach().mean()
        (ce + advantage * log_prob).mean().backward()
        opt.step()
    queries = common.random_targets(test, cfg.total_select, device)
    with torch.no_grad():
        protected, _, _ = attach(targets)
        query, _, _ = attach(queries, relabel=False)
    return common.TriggerGraphs(data, classes, protected, targets, query, queries)


def run(cfg):
    return prepare(cfg).evaluate(cfg)

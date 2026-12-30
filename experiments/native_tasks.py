"""Appendix IV. Native link prediction and graph classification, Table X."""

from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree, to_undirected

from cis import (CISGenerator, OuterConvergence, Regions, alignment_loss, full_alignment,
                 moments, normalized_attributes)
from experiments.task_verify import (GraphProblem, LinkProblem, evaluate_graph, evaluate_link,
                                     graph_model, link_graph, link_logits, link_model,
                                     modulate_graphs, non_edges)
from node_models import device_for, role_config
from pipeline import build_stable_regions, initial_prompt
from prompt_graph.MyPrompt import DualPrompt
from sampling import Neighborhood
from verification import seed_all


def _top_five_percent(entropy):
    return entropy.topk(max(1, int(0.05 * len(entropy)))).indices


def _load_links(cfg, device):
    if cfg.link_dataset.startswith('ogbl'):
        from ogb.linkproppred import PygLinkPropPredDataset
        ds = PygLinkPropPredDataset(name=cfg.link_dataset, root='./data/ogb')
        data, split = ds[0], ds.get_edge_split()
        train = split['train']['edge'].T.to(device)
        test_pos = split['test']['edge'].T.to(device)
        test_neg = split['test']['edge_neg'].T.to(device)
        held_out = [split[part][name].T.to(device) for part in ('valid', 'test')
                    for name in ('edge', 'edge_neg')]
    else:
        from torch_geometric.datasets import Airports
        from torch_geometric.transforms import RandomLinkSplit
        data = Airports(root='./data/Airports', name=cfg.link_dataset)[0]
        tr, va, te = RandomLinkSplit(num_val=0.05, num_test=0.1, is_undirected=True)(data)
        train = tr.edge_label_index[:, tr.edge_label == 1].to(device)
        test_pos = te.edge_label_index[:, te.edge_label == 1].to(device)
        test_neg = te.edge_label_index[:, te.edge_label == 0].to(device)
        held_out = [va.edge_label_index.to(device), te.edge_label_index.to(device)]
    n = data.num_nodes
    mp = to_undirected(train)
    if data.x is None:
        x = F.one_hot(degree(mp[0], num_nodes=n).long().clamp_max(99), num_classes=100).float()
    else:
        x = data.x.to(device).float()
    # Draw training negatives and candidates once, disjoint from each other and both
    # orientations of every held-out pair (including official evaluation negatives).
    forbidden = torch.cat([train, *held_out], dim=1)
    pairs = non_edges(n, forbidden, train.size(1) + cfg.pair_pool_size)
    clean = link_graph(x, mp, train, pairs[:, :train.size(1)])
    return clean, pairs[:, train.size(1):], test_pos, test_neg


def _edge_region(cfg, neighbors, embeddings, u, v):
    if cfg.max_region_size < 2:
        raise ValueError('An enclosing region must fit both endpoints')
    ids = neighbors.neighborhood([u, v], cfg.K_hop)
    anchor = (embeddings[u] + embeddings[v]) / 2
    others = ids[(ids != u) & (ids != v)]
    sim = F.cosine_similarity(anchor[None], embeddings[others], dim=1)
    valid = (sim >= cfg.tau_s).nonzero().flatten()
    keep = valid[sim[valid].argsort(descending=True)[:cfg.max_region_size - 2]]
    return torch.cat((ids.new_tensor([u, v]), others[keep]))


def run_link_native(cfg):
    start = time.perf_counter()
    seed_all(cfg.seed)
    device = device_for(cfg)
    clean, pool, test_pos, test_neg = _load_links(cfg, device)
    x = clean.x
    surrogate = link_model(role_config(cfg, 'surrogate'), clean, surrogate=True)
    with torch.no_grad():
        embeddings = surrogate(x, clean.edge_index)
        scores = link_logits(embeddings, pool)
        probabilities = scores.sigmoid()
        entropy = F.binary_cross_entropy_with_logits(scores, probabilities, reduction='none')
        selected = _top_five_percent(entropy)
        hard_edges = pool[:, selected]
        pseudo = (scores[selected] > 0).float()
    mask = torch.zeros(len(x), dtype=torch.bool, device=device)
    mask[hard_edges.flatten()] = True
    neighbors = Neighborhood(clean.edge_index, len(x))
    regions = Regions([_edge_region(cfg, neighbors, embeddings, u, v)
                       for u, v in hard_edges.T.tolist()], len(x), cfg.trigger_size)
    context = regions.means(x)
    edges = torch.cat((clean.edge_index, regions.edges), 1)
    generator = CISGenerator(x.size(1), cfg.trigger_size, cfg.hidden,
                             normalize=normalized_attributes(x)).to(device)
    prompt = initial_prompt(cfg, x, mask)
    opt_c = torch.optim.Adam(generator.parameters(), lr=cfg.cis_lr)
    opt_p = torch.optim.Adam(prompt.parameters(), lr=cfg.prompt_lr)
    convergence = OuterConvergence(cfg)
    for _ in range(cfg.outer_epochs):
        features = generator(context)
        inner = torch.cat((x, features.detach()))
        for _ in range(cfg.n_inner):
            opt_p.zero_grad()
            z = surrogate(prompt(inner, mask), edges)
            labeled = F.binary_cross_entropy_with_logits(link_logits(z, clean.edge_label_index),
                                                          clean.edge_label, reduction='sum')
            fixed = F.binary_cross_entropy_with_logits(link_logits(z, hard_edges), pseudo,
                                                        reduction='sum')
            (labeled + cfg.beta * fixed).backward()
            opt_p.step()
        opt_c.zero_grad()
        prompt.requires_grad_(False)
        h = surrogate(prompt(torch.cat((x, features)), mask), edges)
        loss = full_alignment(h, regions, cfg.gamma)
        loss.backward()
        opt_c.step()
        prompt.requires_grad_(True)
        if convergence.update(loss):
            break

    with torch.no_grad():
        protected = Data(x=torch.cat((x, generator(context))), edge_index=edges,
                         edge_label_index=clean.edge_label_index, edge_label=clean.edge_label)
    problem = LinkProblem(clean, protected, mask, hard_edges, test_pos, test_neg, native=True)
    result = evaluate_link(cfg, problem, prompt.eval().requires_grad_(False))
    result['outer_steps'] = convergence.steps
    result['metric'].update(n_candidates=pool.size(1), n_hard_edges=hard_edges.size(1))
    result['timing']['total'] = time.perf_counter() - start
    return result


def run_link_ogbl(cfg):
    return run_link_native(cfg)


def incident_features(graph):
    """Mean of the seven-dimensional attributes incident to each PPA node."""
    features = graph.edge_attr.float()
    src, dst = graph.edge_index
    total = features.new_zeros((graph.num_nodes, features.size(1)))
    total.index_add_(0, src, features)
    total.index_add_(0, dst, features)
    counts = torch.bincount(torch.cat((src, dst)), minlength=graph.num_nodes)
    return total / counts.clamp_min(1)[:, None]


@dataclass
class GraphRegion:
    position: int
    region: torch.Tensor
    edges: torch.Tensor
    context: torch.Tensor
    pseudo: int


class GraphView(torch.utils.data.Dataset):
    """Build an individual graph with its optional CIS only when the loader asks."""

    def __init__(self, ds, indices, ppa, plans=None, features=None):
        self.ds = ds
        self.ids = [int(i) for i in indices]
        self.ppa = ppa
        self.plans = plans or {}
        self.features = features

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, pos):
        key = self.ids[pos]
        g = self.ds[key]
        if self.ppa:
            x = incident_features(g)
        elif g.x is None:
            d = degree(g.edge_index[0], num_nodes=g.num_nodes).long().clamp_max(99)
            x = F.one_hot(d, num_classes=100).float()
        else:
            x = g.x.float()
        n, edges = len(x), g.edge_index
        plan = self.plans.get(key)
        if plan is not None:
            x = torch.cat((x, self.features[plan.position]))
            edges = torch.cat((edges, plan.edges), 1)
        hard = torch.zeros(len(x), dtype=torch.bool)
        if plan is not None:
            hard[plan.region] = True
        return Data(x=x, edge_index=edges, y=g.y.view(-1)[:1].long(),
                    hard_mask=hard, original_mask=torch.arange(len(x)) < n,
                    pseudo=torch.tensor([plan.pseudo if plan is not None else -1]))


@torch.no_grad()
def _select_graphs(model, view, device):
    entropies, labels = [], []
    total = None
    count = 0
    for batch in DataLoader(view, batch_size=64):
        batch = batch.to(device)
        logp = model(batch.x, batch.edge_index, batch.batch).log_softmax(1)
        entropies.append(-(logp.exp() * logp).sum(1).cpu())
        labels.append(logp.argmax(1).cpu())
        sums = batch.x.double().sum(0)
        total = sums if total is None else total + sums
        count += len(batch.x)
    hard = _top_five_percent(torch.cat(entropies))
    return hard, torch.cat(labels)[hard], total, count


@torch.no_grad()
def _graph_regions(cfg, view, positions, labels, gnn, device):
    plans = {}
    for i, pos in enumerate(positions.tolist()):
        g = view[pos].to(device)
        anchor = degree(g.edge_index[0], num_nodes=g.num_nodes).argmax().view(1)
        embeddings = gnn(g.x, g.edge_index)
        regions = build_stable_regions(cfg, device, g.edge_index, embeddings, anchor, g.num_nodes)
        region = regions[int(anchor)]
        block = Regions([region], g.num_nodes, cfg.trigger_size)
        plans[view.ids[pos]] = GraphRegion(i, region.cpu(), block.edges.cpu(),
                                          g.x[region].mean(0).cpu(), int(labels[i]))
    return plans


def _generate(generator, plans, device):
    context = torch.stack([p.context for p in plans.values()]).to(device)
    return generator(context).view(len(plans), generator.trigger_size, -1)


def _graph_optimization(cfg, device, train, plans, surrogate, total, count, dim):
    hard_count = sum(len(p.region) for p in plans.values())
    hard_sum = sum(p.context.double() * len(p.region) for p in plans.values()).to(device)
    prompt = DualPrompt(dim).to(device)
    if cfg.prompt_init == 'mean':
        with torch.no_grad():
            prompt.P_hard.copy_(hard_sum / hard_count)
            prompt.P_soft.copy_((total - hard_sum) / (count - hard_count))
    generator = CISGenerator(dim, cfg.trigger_size, cfg.hidden).to(device)
    opt_c = torch.optim.Adam(generator.parameters(), lr=cfg.cis_lr)
    opt_p = torch.optim.Adam(prompt.parameters(), lr=cfg.prompt_lr)
    convergence = OuterConvergence(cfg)
    for _ in range(cfg.outer_epochs):
        generated = _generate(generator, plans, device)
        fixed = generated.detach().cpu()
        protected = GraphView(train.ds, train.ids, train.ppa, plans, fixed)
        loader = DataLoader(protected, batch_size=64, shuffle=True)
        for _ in range(cfg.n_inner):
            opt_p.zero_grad()
            # Accumulate minibatches so a step covers all training labels and the
            # fixed pseudo-labels of the selected hard training graphs.
            for batch in loader:
                batch = batch.to(device)
                x = modulate_graphs(prompt, batch)
                logits = surrogate(x, batch.edge_index, batch.batch)
                loss = F.cross_entropy(logits, batch.y, reduction='sum')
                hard = batch.pseudo >= 0
                if hard.any():
                    loss = loss + cfg.beta * F.cross_entropy(
                        logits[hard], batch.pseudo[hard], reduction='sum')
                loss.backward()
            opt_p.step()

        # The loader collates dynamic CIS rows. Accumulate gradients at those rows,
        # then backpropagate once through the batched generator, never the inner loop.
        opt_c.zero_grad()
        prompt.requires_grad_(False)
        rows = fixed.requires_grad_(True)
        hard_view = GraphView(train.ds, plans.keys(), train.ppa, plans, rows)
        outer_loss = generated.new_zeros(())
        for batch in DataLoader(hard_view, batch_size=64):
            batch = batch.to(device)
            h = surrogate.gnn(modulate_graphs(prompt, batch), batch.edge_index)
            losses = []
            bounds = batch.ptr.tolist()
            for a, b in zip(bounds, bounds[1:]):
                original = h[a:b - cfg.trigger_size]
                cis = h[b - cfg.trigger_size:b]
                centroid = h[a:b][batch.hard_mask[a:b]].mean(0, keepdim=True)
                losses.append(alignment_loss(cis, moments(original), centroid, cfg.gamma))
            batch_loss = torch.stack(losses).sum() / len(plans)
            outer_loss += batch_loss.detach()
            batch_loss.backward()
        generated.backward(rows.grad.to(device))
        opt_c.step()
        prompt.requires_grad_(True)
        if convergence.update(outer_loss):
            break
    return generator.eval().requires_grad_(False), prompt.eval().requires_grad_(False), convergence.steps


def run_graph_ogbg(cfg):
    start = time.perf_counter()
    seed_all(cfg.seed)
    device = device_for(cfg)
    ppa = cfg.graph_dataset == 'ogbg-ppa'
    if cfg.graph_dataset.startswith('ogbg'):
        from ogb.graphproppred import PygGraphPropPredDataset
        ds = PygGraphPropPredDataset(name=cfg.graph_dataset, root='./data/ogb')
        split = ds.get_idx_split()
        train_ids, test_ids = split['train'], split['test']
    else:
        from torch_geometric.datasets import TUDataset
        ds = TUDataset(root='./data/TU', name=cfg.graph_dataset)
        perm = torch.randperm(len(ds))
        train_ids, test_ids = perm[:int(0.6 * len(ds))], perm[int(0.8 * len(ds)):]
    train, test = GraphView(ds, train_ids, ppa), GraphView(ds, test_ids, ppa)
    dim, classes = train[0].x.size(1), ds.num_classes
    surrogate = graph_model(role_config(cfg, 'surrogate'), device, train, dim, classes, surrogate=True)
    tr_hard, tr_labels, total, count = _select_graphs(surrogate, train, device)
    plans = _graph_regions(cfg, train, tr_hard, tr_labels, surrogate.gnn, device)
    generator, prompt, steps = _graph_optimization(
        cfg, device, train, plans, surrogate, total, count, dim)
    te_hard, te_labels, _, _ = _select_graphs(surrogate, test, device)
    test_plans = _graph_regions(cfg, test, te_hard, te_labels, surrogate.gnn, device)
    train_features = _generate(generator, plans, device).cpu()
    test_features = _generate(generator, test_plans, device).cpu()
    problem = GraphProblem(train, GraphView(ds, train_ids, ppa, plans, train_features), test,
                           GraphView(ds, test_ids, ppa, test_plans, test_features),
                           GraphView(ds, test_plans.keys(), ppa, test_plans, test_features),
                           dim, classes)
    result = evaluate_graph(cfg, problem, prompt)
    result['outer_steps'] = steps
    result['metric'].update(n_hard_train=len(plans), n_hard_test=len(test_plans))
    result['timing']['total'] = time.perf_counter() - start
    return result

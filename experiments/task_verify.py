"""Appendix IV. Induced tasks share one node-level protection and target partition."""

from argparse import Namespace
from dataclasses import dataclass
import time

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_undirected

from node_models import build_gnn, device_for, role_config
from pipeline import build_perturbation, evaluate_protection, initial_prompt
from sampling import Neighborhood
from verification import evaluate_populations


def link_logits(z, pairs):
    return torch.cat([(z[u] * z[v]).sum(-1) for u, v in pairs.split(65536, dim=1)])


def link_model(cfg, graph, *, surrogate=False):
    model = build_gnn(cfg, graph.x.size(1), graph.x.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train_lr, weight_decay=cfg.weight_decay)
    for _ in range(cfg.surrogate_epochs if surrogate else cfg.epochs):
        opt.zero_grad()
        h = model(graph.x, graph.edge_index)
        loss = F.binary_cross_entropy_with_logits(link_logits(h, graph.edge_label_index),
                                                   graph.edge_label)
        loss.backward()
        opt.step()
    return model.eval().requires_grad_(False)


def pair_keys(edges, n):
    u, v = edges
    return torch.minimum(u, v) * n + torch.maximum(u, v)


def non_edges(n, forbidden, count, *, generator=None):
    """Unique undirected pairs without self-loops or overlaps with any supplied split."""
    if count < 1:
        raise ValueError('Provide a positive pair count')
    valid = forbidden[0] != forbidden[1]
    blocked = pair_keys(forbidden[:, valid], n).unique()
    available = n * (n - 1) // 2 - len(blocked)
    if count > available:
        raise ValueError(f'Only {available} distinct unobserved pairs are available')
    selected = blocked.new_empty(0)
    while len(selected) < count:
        draw = max(128, 2 * (count - len(selected)))
        u, v = torch.randint(n, (2, draw), device=blocked.device, generator=generator)
        candidate = pair_keys(torch.stack((u, v))[:, u != v], n).unique()
        position = torch.searchsorted(blocked, candidate)
        if len(blocked):
            candidate = candidate[blocked[position.clamp_max(len(blocked) - 1)] != candidate]
        selected = torch.cat((selected, candidate)).unique()
    chosen = selected[torch.randperm(len(selected), device=selected.device, generator=generator)[:count]]
    return torch.stack((chosen // n, chosen % n))


def link_graph(x, edges, positive, negative):
    labels = torch.cat((x.new_ones(positive.size(1)), x.new_zeros(negative.size(1))))
    return Data(x=x, edge_index=edges, edge_label_index=torch.cat((positive, negative), 1),
                edge_label=labels)


@dataclass
class LinkProblem:
    clean: Data
    protected: Data
    hard_mask: torch.Tensor
    query: torch.Tensor
    test_positive: torch.Tensor
    test_negative: torch.Tensor
    native: bool = False
    query_graph: object = None


def induced_link(cfg, P):
    """Shared 80/20 split. Held-out edges never enter the message-passing graph."""
    n = P.num_orig
    edges = P.data.edge_index
    keys = pair_keys(edges[:, edges[0] != edges[1]], n).unique()
    # Keep the split independent of random draws by a method's generator or optimizer.
    generator = torch.Generator(device=edges.device).manual_seed(cfg.seed)
    keys = keys[torch.randperm(len(keys), device=keys.device, generator=generator)]
    positive = torch.stack((keys // n, keys % n))
    negative = non_edges(n, edges, len(keys), generator=generator)
    cut = int(0.8 * len(keys))
    train_pos, test_pos = positive[:, :cut], positive[:, cut:]
    train_neg, test_neg = negative[:, :cut], negative[:, cut:]
    mp = to_undirected(train_pos)
    all_edges = P.perturbed_data.edge_index
    extra = all_edges[:, (all_edges >= n).any(0)]
    protected_mp = torch.cat((mp, extra), 1)
    clean = link_graph(P.data.x, mp, train_pos, train_neg)
    protected = link_graph(P.perturbed_data.x, protected_mp, train_pos, train_neg)
    test = torch.cat((test_pos, test_neg), dim=1)
    query = test[:, P.hard_mask[test].any(0)]
    if query.size(1) == 0:
        raise ValueError('No test edges are incident to the hard nodes')
    problem = LinkProblem(clean, protected, P.hard_mask, query, test_pos, test_neg)
    if hasattr(P, 'query_data'):
        q = P.query_data
        query_extra = q.edge_index[:, (q.edge_index >= n).any(0)]
        problem.query_graph = Data(x=q.x, edge_index=torch.cat((mp, query_extra), 1))
    return problem


def fit_link_prompt(cfg, P, problem):
    graph = problem.protected
    surrogate = link_model(role_config(cfg, 'surrogate'), graph, surrogate=True)
    prompt = initial_prompt(cfg, P.data.x, P.hard_mask)
    optimizer = torch.optim.Adam(prompt.parameters(), lr=cfg.prompt_lr)
    for _ in range(cfg.outer_epochs * cfg.n_inner):
        optimizer.zero_grad()
        x = prompt(graph.x, P.hard_mask)
        h = surrogate(x, graph.edge_index)
        bce = F.binary_cross_entropy_with_logits(link_logits(h, graph.edge_label_index),
                                                  graph.edge_label, reduction='sum')
        # The node consistency term uses frozen predictions, never node class labels.
        node_h = P.surrogate_gnn(x, graph.edge_index)[P.hard_nodes]
        consistency = F.cross_entropy(P.surrogate_cls(node_h)[0],
                                      P.pseudo_labels[P.hard_nodes], reduction='sum')
        (bce + cfg.beta * consistency).backward()
        optimizer.step()
    return prompt.eval().requires_grad_(False)


def hits_at_50(positive, negative):
    """Official shared negative-pool rule. A tie with rank 50 does not count."""
    if len(negative) < 50:
        return 1.0
    return (positive > negative.topk(50).values[-1]).float().mean().item()


def evaluate_link(cfg, problem, prompt):
    graph = problem.protected
    query_graph = problem.query_graph if problem.query_graph is not None else graph
    with torch.no_grad():
        xq = (prompt(query_graph.x, problem.hard_mask, zeta=cfg.zeta)
              if prompt is not None else query_graph.x)

    def train(role, index):
        data = graph if role in ('protected', 'legal') else problem.clean
        return link_model(role_config(cfg, role), data)

    @torch.no_grad()
    def predict(model):
        z = model(xq, query_graph.edge_index)
        p = link_logits(z, problem.query).sigmoid()
        return torch.stack((1 - p, p), 1)

    @torch.no_grad()
    def utility(model, role):
        data = problem.clean if role == 'clean' else graph
        z = model(data.x, data.edge_index)
        pos = link_logits(z, problem.test_positive)
        neg = link_logits(z, problem.test_negative)
        if problem.native:
            # Hits@50 against the same pool of official negative test edges.
            return hits_at_50(pos, neg)
        return torch.cat((pos > 0, neg <= 0)).float().mean().item()

    return evaluate_populations(cfg, train, predict, utility,
                                utility_name='hits_at_50' if problem.native else 'edge_accuracy')


class GraphHead(nn.Module):
    def __init__(self, gnn, hidden, num_classes):
        super().__init__()
        self.gnn = gnn
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, num_classes))

    def forward(self, x, edges, batch):
        return self.mlp(global_mean_pool(self.gnn(x, edges), batch))


def graph_model(cfg, device, graphs, dim, classes, *, surrogate=False):
    model = GraphHead(build_gnn(cfg, dim, device), cfg.hidden, classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train_lr, weight_decay=cfg.weight_decay)
    loader = DataLoader(graphs, batch_size=64, shuffle=True)
    for _ in range(cfg.surrogate_epochs if surrogate else cfg.epochs):
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            F.cross_entropy(logits, batch.y.view(-1)).backward()
            optimizer.step()
    return model.eval().requires_grad_(False)


def modulate_graphs(prompt, batch, zeta=1.0):
    if prompt is None:
        return batch.x
    return prompt(batch.x, batch.hard_mask, zeta=zeta, original_mask=batch.original_mask)


@torch.no_grad()
def graph_predictions(model, view, device, prompt=None, zeta=1.0):
    outputs = []
    for batch in DataLoader(view, batch_size=64):
        batch = batch.to(device)
        x = modulate_graphs(prompt, batch, zeta)
        outputs.append(model(x, batch.edge_index, batch.batch).softmax(1).cpu())
    return torch.cat(outputs)


class InducedGraphs(torch.utils.data.Dataset):
    """Cache topology only. Distances govern truncation and expansion, never labels."""

    def __init__(self, cfg, P, protected):
        graph = P.perturbed_data if protected else P.data
        self.n = P.num_orig
        self.x, self.y = graph.x.cpu(), P.data.y.cpu()
        self.hard = F.pad(P.hard_mask.cpu(), (0, graph.num_nodes - self.n), value=False)
        self.neighbors = Neighborhood(graph.edge_index.cpu(), graph.num_nodes)
        self.minimum, self.maximum = cfg.min_graph_size, cfg.max_graph_size
        if not 1 <= self.minimum <= self.maximum:
            raise ValueError('Expected 1 <= min_graph_size <= max_graph_size')
        self.topology = {}

    def __len__(self):
        return self.n

    def __getitem__(self, center):
        center = int(center)
        if center not in self.topology:
            ids = self.neighbors.neighborhood([center], 2, self.minimum, self.maximum)
            # Reserve space for the attached CIS even at a high-degree center.
            attached = [v for v in self.neighbors.neighbors(center).tolist() if v >= self.n]
            if attached:
                ordered = list(dict.fromkeys([center, *attached, *ids.tolist()]))
                ids = torch.tensor(ordered[:self.maximum])
            self.topology[center] = ids, self.neighbors.induced(ids.tolist())
        ids, edges = self.topology[center]
        return Data(x=self.x[ids], edge_index=edges, y=self.y[center].view(1),
                    hard_mask=self.hard[ids], original_mask=ids < self.n)


@dataclass
class GraphProblem:
    clean_train: object
    protected_train: object
    clean_test: object
    protected_test: object
    query: object
    dim: int
    classes: int


def induced_graph(cfg, P):
    clean = InducedGraphs(cfg, P, False)
    protected = InducedGraphs(cfg, P, True)
    train, test = P.train_idx.tolist(), P.test_idx.tolist()
    hard_test = P.test_idx[P.hard_mask[P.test_idx]].tolist()
    if not hard_test:
        raise ValueError('No test subgraphs have a hard center')
    query = (InducedGraphs(cfg, Namespace(**{**vars(P), 'perturbed_data': P.query_data}), True)
             if hasattr(P, 'query_data') else protected)
    subset = torch.utils.data.Subset
    return GraphProblem(subset(clean, train), subset(protected, train), subset(clean, test),
                        subset(protected, test), subset(query, hard_test),
                        P.feature_dim, P.num_classes)


def fit_graph_prompt(cfg, P, problem):
    device = P.data.x.device
    surrogate = graph_model(role_config(cfg, 'surrogate'), device, problem.protected_train,
                            problem.dim, problem.classes, surrogate=True)
    prompt = initial_prompt(cfg, P.data.x, P.hard_mask)
    optimizer = torch.optim.Adam(prompt.parameters(), lr=cfg.prompt_lr)
    loader = DataLoader(problem.protected_train, batch_size=64, shuffle=True)
    batches = iter(loader)
    for _ in range(cfg.outer_epochs * cfg.n_inner):
        batch = next(batches, None)
        if batch is None:
            batches = iter(loader)
            batch = next(batches)
        batch = batch.to(device)
        optimizer.zero_grad()
        x = modulate_graphs(prompt, batch)
        logits = surrogate(x, batch.edge_index, batch.batch)
        F.cross_entropy(logits, batch.y.view(-1), reduction='sum').backward()
        optimizer.step()
    return prompt.eval().requires_grad_(False)


def evaluate_graph(cfg, problem, prompt):
    device = device_for(cfg)

    def train(role, index):
        graphs = problem.protected_train if role in ('protected', 'legal') else problem.clean_train
        return graph_model(role_config(cfg, role), device, graphs, problem.dim, problem.classes)

    def predict(model):
        return graph_predictions(model, problem.query, device, prompt, cfg.zeta)

    @torch.no_grad()
    def utility(model, role):
        view = problem.clean_test if role == 'clean' else problem.protected_test
        correct = 0
        for batch in DataLoader(view, batch_size=64):
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            correct += int((logits.argmax(1) == batch.y.view(-1)).sum())
        return correct / len(view)

    return evaluate_populations(cfg, train, predict, utility, utility_name='graph_accuracy')


def run_induced(cfg, source, target, P=None):
    """Optimize the prompt for the source task once, then freeze it for the target."""
    start = time.perf_counter()
    if P is None:
        P = build_perturbation(cfg, device_for(cfg))
    edge = induced_link(cfg, P) if 'link' in (source, target) else None
    graph = induced_graph(cfg, P) if 'graph' in (source, target) else None
    if source == 'link':
        P.prompt = fit_link_prompt(cfg, P, edge)
    elif source == 'graph':
        P.prompt = fit_graph_prompt(cfg, P, graph)
    if target == 'link':
        result = evaluate_link(cfg, edge, P.prompt)
    elif target == 'graph':
        result = evaluate_graph(cfg, graph, P.prompt)
    elif target == 'node':
        result = evaluate_protection(cfg, P)
    else:
        raise ValueError(target)
    result['timing'].update(P.timing, total=time.perf_counter() - start)
    result['source_task'], result['target_task'] = source, target
    return result


def run_link(cfg):
    if cfg.link_dataset not in ('induced', 'Cora'):
        from experiments.native_tasks import run_link_native
        return run_link_native(cfg)
    return run_induced(cfg, 'link', 'link')


def run_graph(cfg):
    if cfg.graph_dataset != 'induced':
        from experiments.native_tasks import run_graph_ogbg
        return run_graph_ogbg(cfg)
    return run_induced(cfg, 'graph', 'graph')


def run(cfg):
    if cfg.task == 'graph':
        return run_graph(cfg)
    if cfg.task == 'link':
        return run_link(cfg)
    return run_induced(cfg, 'node', 'node')

"""Shared training, model-service boundary and unprompted node utility."""

from argparse import Namespace
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from attacks import OutlierDetector, prune, rigbd
from model import GCN, GAT, GIN, GraphSAGE
from model.NodeClassifier import NodeClassifier
from sampling import Neighborhood, SAMPLED, local_queries
from verification import evaluate_populations


ENCODERS = {'GCN': GCN, 'GAT': GAT, 'GraphSage': GraphSAGE, 'GraphSAGE': GraphSAGE, 'GIN': GIN}


def device_for(cfg):
    return torch.device(f'cuda:{cfg.device_id}' if not cfg.no_cuda and torch.cuda.is_available()
                        else 'cpu')


def role_config(cfg, role):
    """Only local models determine the reference architecture and calibration."""
    local = cfg.surrogate_model or cfg.model
    arch = local if role in ('legal', 'calibration', 'surrogate') else cfg.suspect_model or cfg.model
    return Namespace(**{**vars(cfg), 'model': arch})


def build_gnn(cfg, input_dim, device):
    return ENCODERS[cfg.model](input_dim, cfg.hidden, num_layer=cfg.num_layer,
                               drop_ratio=cfg.dropout).to(device)


def _fit(cfg, gnn, cls, x, edges, y, indices, epochs, lr, detection=None):
    if not len(indices):
        raise ValueError('No labeled training nodes remain')
    optimizer = torch.optim.Adam([*gnn.parameters(), *cls.parameters()], lr=lr,
                                 weight_decay=cfg.weight_decay)
    sampler = Neighborhood(edges, len(x)) if cfg.dataset in SAMPLED else None
    rng = np.random.default_rng(torch.initial_seed())
    for _ in range(epochs):
        gnn.train()
        cls.train()
        batches = sampler.batches(indices, rng, shuffle=True) if sampler else [None]
        for batch in batches:
            optimizer.zero_grad()
            if batch is None:
                ids = indices
                h = gnn(x, edges)[ids]
            else:
                ids = batch.nodes[:batch.size]
                h = gnn(x[batch.nodes], batch.edges)[:batch.size]
            logits = cls(h)[0]
            loss = (F.cross_entropy(logits, y[ids], reduction='sum') if detection is None else
                    detection.loss(logits, y[ids], ids))
            loss.backward()
            optimizer.step()
    gnn.eval()
    cls.eval()


def train_node_model(cfg, device, feature_dim, num_classes, x, edge_index, y,
                     train_idx, *, detection=None):
    gnn = build_gnn(cfg, feature_dim, device)
    cls = NodeClassifier(cfg.hidden, num_classes, inner_dim=cfg.hidden,
                         dropout=cfg.dropout).to(device)
    _fit(cfg, gnn, cls, x, edge_index, y, train_idx, cfg.epochs, cfg.train_lr, detection)
    return gnn, cls


@torch.no_grad()
def encode_nodes(cfg, gnn, x, edge_index, ids):
    if cfg.dataset not in SAMPLED:
        return gnn(x, edge_index)[ids]
    sampler = Neighborhood(edge_index, len(x))
    rng = np.random.default_rng(cfg.seed)
    return torch.cat([gnn(x[b.nodes], b.edges)[:b.size] for b in sampler.batches(ids, rng)])


def fit_surrogate(cfg, device, data, train_idx, feature_dim, num_classes):
    local = role_config(cfg, 'surrogate')
    local.epochs = cfg.surrogate_epochs
    gnn, cls = train_node_model(local, device, feature_dim, num_classes,
                                data.x, data.edge_index, data.y, train_idx)
    gnn.requires_grad_(False)
    cls.requires_grad_(False)
    ids = torch.arange(data.num_nodes, device=device)
    embeddings = encode_nodes(cfg, gnn, data.x, data.edge_index, ids)
    return gnn, cls, embeddings, cls(embeddings)[0]


def train_surrogate(cfg, device, data, train_idx, test_idx, feature_dim, num_classes):
    """Compatibility helper for the graph baselines."""
    gnn, cls, _, logits = fit_surrogate(cfg, device, data, train_idx, feature_dim, num_classes)
    correct = logits.argmax(1) == data.y
    return gnn, cls, logits, correct[train_idx].float().mean().item(), correct[test_idx].float().mean().item()


@dataclass
class NodeService:
    """Local simulation. The owner receives only query responses, in target order."""

    gnn: torch.nn.Module
    cls: torch.nn.Module
    graph: object
    detector: object = None
    mapping: object = None

    @torch.no_grad()
    def __call__(self, x, edges, targets):
        if self.detector is None:
            return self.cls(self.gnn(x, edges)[targets])[0].softmax(1)
        filtered, mapping = self.detector.filter(x, edges)
        ids = mapping[targets]
        valid = ids >= 0
        out = x.new_full((len(targets), self.cls.lin2.out_features), float('nan'))
        if valid.any():
            h = self.gnn(filtered.x, filtered.edge_index)[ids[valid]]
            out[valid] = self.cls(h)[0].softmax(1)
        return out

    @torch.no_grad()
    def accuracy(self, cfg, clean, test_idx):
        """Keep the full original denominator, including OD removals and hard nodes."""
        ids = test_idx if self.mapping is None else self.mapping[test_idx]
        valid = ids >= 0
        if not valid.any():
            return 0.0
        h = encode_nodes(cfg, self.gnn, self.graph.x, self.graph.edge_index, ids[valid])
        correct = self.cls(h)[0].argmax(1) == clean.y[test_idx[valid]]
        return correct.sum().item() / len(test_idx)


def fit_service(cfg, device, graph, indices, num_classes, *, clean=None, attack='none'):
    """Only the positive suspected models undergo the specified defense."""
    detector = mapping = detection = None
    if attack == 'prune':
        graph = prune(graph, cfg.attack_ratio)
    elif attack == 'od':
        detector = OutlierDetector(graph, cfg.ae_epochs)
        graph, mapping = detector.filter(graph.x, graph.edge_index, graph.y)
        indices = mapping[indices]
        indices = indices[indices >= 0]
    elif attack == 'rigbd':
        pilot, head = train_node_model(cfg, device, graph.x.size(1), num_classes, graph.x,
                                       graph.edge_index, graph.y, indices)

        def predict(edges):
            return head(encode_nodes(cfg, pilot, graph.x, edges, indices))[0]

        detection = rigbd(graph, indices, predict, cfg.rigbd_trials, cfg.rigbd_drop)
        del pilot, head
    elif attack not in ('none', 'finetune'):
        raise ValueError(attack)
    gnn, cls = train_node_model(cfg, device, graph.x.size(1), num_classes, graph.x,
                                graph.edge_index, graph.y, indices, detection=detection)
    if attack == 'finetune':
        labeled = clean.train_mask.nonzero().flatten()
        take = max(1, int(0.1 * len(labeled)))
        subset = labeled[torch.randperm(len(labeled), device=device)[:take]]
        _fit(cfg, gnn, cls, clean.x, clean.edge_index, clean.y, subset, 50, 1e-3)
    return NodeService(gnn, cls, graph, detector, mapping)


@torch.no_grad()
def make_queries(cfg, graph, targets, prompt, hard_mask, num_orig):
    """Prepare the same query graphs for the local reference and every black box."""
    if cfg.dataset in SAMPLED:
        queries = []
        for nodes, edges, centers, hard, original in local_queries(graph, targets, num_orig, cfg.seed):
            x = graph.x[nodes]
            if hasattr(prompt, 'graph_input'):
                x, edges = prompt.graph_input(x, edges, hard, num_orig, cfg.zeta,
                                               original_mask=original)
            elif prompt is not None:
                x = prompt(x, hard, zeta=cfg.zeta, original_mask=original)
            queries.append((x, edges, centers))
        return queries
    x, edges = graph.x, graph.edge_index
    if prompt is not None:
        if hasattr(prompt, 'graph_input'):
            x, edges = prompt.graph_input(x, edges, hard_mask, num_orig, cfg.zeta)
        else:
            x = prompt(x, hard_mask[:num_orig], zeta=cfg.zeta)
    return [(x, edges, targets)]


@torch.no_grad()
def query_predictions(service, queries, output='probabilities'):
    """Call the API once per graph. Never inspect the service's model or weights."""
    if output not in ('probabilities', 'logits', 'labels'):
        raise ValueError(output)
    answers = []
    for x, edges, targets in queries:
        response = torch.as_tensor(service(x, edges, targets))
        if output == 'labels':
            response = response.flatten()
        elif response.ndim != 2:
            raise ValueError('Request labels for a hard-label service')
        elif output == 'logits':
            response = response.float().softmax(1)
        if len(response) != len(targets):
            raise ValueError('Each requested target must have a response in query order')
        answers.append(response)
    return torch.cat(answers)


def evaluate_nodes(cfg, device, clean, protected, num_classes, train_idx, test_idx,
                   predict, *, extra_graphs=None, scalar_score=None, scalar_threshold=None,
                   protected_idx=None):
    extra_graphs = extra_graphs or {}

    def train(role, index):
        local = role_config(cfg, role)
        if role in extra_graphs:
            graph = extra_graphs[role]
            ids = graph.train_mask.nonzero().flatten()
        elif role in ('legal', 'protected'):
            graph = protected
            ids = train_idx if protected_idx is None else protected_idx
        else:
            graph, ids = clean, train_idx
        return fit_service(local, device, graph, ids, num_classes, clean=clean,
                           attack=cfg.attack if role == 'protected' else 'none')

    return evaluate_populations(
        cfg, train, predict, lambda model, role: model.accuracy(cfg, clean, test_idx),
        scalar_score=scalar_score, scalar_threshold=scalar_threshold,
        extra_roles=tuple(extra_graphs))

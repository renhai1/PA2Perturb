"""Common target budgets, graphs and evaluation protocols for node baselines."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Data

from node_models import device_for, evaluate_nodes, make_queries, query_predictions
from pipeline import load_data
from verification import seed_all, timestamp

TARGET_CLASS = 0


def setup(cfg):
    device = device_for(cfg)
    seed_all(cfg.seed)
    data, num_classes, feature_dim = load_data(cfg, device)
    train_idx = data.train_mask.nonzero().flatten()
    test_idx = data.test_mask.nonzero().flatten()
    return device, data, num_classes, feature_dim, train_idx, test_idx


def budget(cfg):
    return cfg.total_select if cfg.poison_budget is None else cfg.poison_budget


def random_targets(indices, n, device):
    perm = torch.randperm(len(indices), device=device)
    return indices[perm[:min(n, len(indices))]]


def er_trigger_edges(num_nodes, p, device):
    pairs = torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)
    edges = pairs[:, torch.rand(pairs.size(1), device=device) < p]
    return torch.cat((edges, edges.flip(0)), dim=1)


def inject_trigger(data, targets, trig_x, trig_internal, target_class, relabel=True):
    """A static trigger is [size,d]. Adaptive triggers are [targets,size,d]."""
    if trig_x.ndim == 2:
        trig_x = trig_x.unsqueeze(0).expand(len(targets), -1, -1)
    count, size, dim = trig_x.shape
    if count != len(targets):
        raise ValueError('One generated trigger is required per target')
    nodes = torch.arange(data.num_nodes, data.num_nodes + count * size, device=data.x.device)
    attach = torch.stack((nodes, targets.repeat_interleave(size)))
    if isinstance(trig_internal, list):
        internal = torch.cat([edges + data.num_nodes + i * size
                              for i, edges in enumerate(trig_internal)], 1)
    else:
        internal = (trig_internal[:, None, :] + nodes[::size][None, :, None]).reshape(2, -1)
    edges = torch.cat((data.edge_index, internal, attach, attach.flip(0)), dim=1)
    y = torch.cat((data.y, data.y.new_full((len(nodes),), -1)))
    if relabel:
        y[targets] = target_class
    return Data(x=torch.cat((data.x, trig_x.reshape(-1, dim))), edge_index=edges, y=y), nodes


def induced_result(cfg, data, num_classes, protected, query, targets):
    """Carry the baseline's protection and query into the induced task's readout."""
    from experiments.task_verify import run_induced
    hard = torch.zeros_like(data.train_mask)
    hard[targets] = True
    P = SimpleNamespace(data=data, num_classes=num_classes, num_orig=data.num_nodes,
                        feature_dim=data.x.size(1), hard_mask=hard, hard_nodes=targets,
                        train_idx=data.train_mask.nonzero().flatten(),
                        test_idx=data.test_mask.nonzero().flatten(),
                        perturbed_data=protected, query_data=query, prompt=None, timing={})
    return run_induced(cfg, 'node', cfg.task, P)


def score_result(cfg, data, classes, protected, query, targets, score, threshold):
    if cfg.task in ('link', 'graph'):
        return induced_result(cfg, data, classes, protected, query, targets)
    started = timestamp(cfg)
    queries = make_queries(cfg, query, targets, None, None, data.num_nodes)
    query_time = timestamp(cfg) - started
    result = evaluate_nodes(cfg, data.x.device, data, protected, classes,
                            data.train_mask.nonzero().flatten(), data.test_mask.nonzero().flatten(),
                            lambda model: query_predictions(model, queries), scalar_score=score,
                            scalar_threshold=threshold)
    result['timing']['query_build'] = query_time
    result['timing']['verification'] += query_time
    return result


@dataclass
class TriggerGraphs:
    """Pair the protected training graph with the corresponding verification query."""

    data: Data
    num_classes: int
    protected: Data
    targets: torch.Tensor
    query: Data
    query_nodes: torch.Tensor

    def evaluate(self, cfg):
        return backdoor_result(cfg, self.data, self.num_classes, self.protected,
                               self.query, self.query_nodes)


def backdoor_result(cfg, data, num_classes, poisoned, query_data, query_nodes,
                    target_class=TARGET_CLASS):
    expected = (target_class.detach().cpu().numpy() if torch.is_tensor(target_class)
                else np.full(len(query_nodes), target_class))

    def recovery(reference, suspect, ids):
        return np.mean(suspect[ids].argmax(1) == expected[ids])

    score = None if cfg.baseline_protocol == 'unified' else recovery
    return score_result(cfg, data, num_classes, poisoned, query_data, query_nodes, score,
                        cfg.asr_threshold)
